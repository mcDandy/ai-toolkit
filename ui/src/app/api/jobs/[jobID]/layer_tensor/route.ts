import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';

// Draws one tensor as a grayscale image, straight out of the checkpoint.
//
// Storing a picture per tensor per checkpoint would cost more than the weights
// themselves, so nothing is kept: the safetensors header is read (a few KB at
// the head of the file), then only that tensor's byte range. A 336x448 LoKr
// factor is a 300 KB read out of a multi-gigabyte file, which is why this can
// run on hover rather than at save time.
//
// The response is raw Uint8 grayscale -- one byte per output pixel -- with the
// geometry in X-Tensor-* headers. An <img> cannot send the bearer token, so the
// client fetches this with apiClient and paints it into a canvas itself.
//
// Values are scaled symmetrically about zero (mid gray = 0), because weights
// are centred and a min-max scale would let one outlier flatten everything
// else. Non-finite values paint black and are counted in X-Tensor-Nonfinite:
// a layer going NaN is the thing worth seeing here.

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const STEP_RE = /_(\d+)\.safetensors$/;
const DEFAULT_DIM = 256;
const MAX_DIM = 512;
// a safetensors header is JSON at the head of the file; anything larger than
// this is a corrupt length field rather than a real model
const MAX_HEADER_BYTES = 100_000_000;

interface TensorMeta {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

async function readHeader(file: string): Promise<{ meta: Record<string, TensorMeta>; dataStart: number }> {
  const fd = await fs.promises.open(file, 'r');
  try {
    const lenBuf = Buffer.alloc(8);
    const { bytesRead } = await fd.read(lenBuf, 0, 8, 0);
    if (bytesRead < 8) throw new Error('file is too short to be a safetensors');
    const headerLen = Number(lenBuf.readBigUInt64LE(0));
    if (headerLen <= 0 || headerLen > MAX_HEADER_BYTES) throw new Error('invalid safetensors header length');

    const headerBuf = Buffer.alloc(headerLen);
    await fd.read(headerBuf, 0, headerLen, 8);
    const meta = JSON.parse(headerBuf.toString('utf-8'));
    return { meta, dataStart: 8 + headerLen };
  } finally {
    await fd.close();
  }
}

async function readRange(file: string, start: number, length: number): Promise<Buffer> {
  const fd = await fs.promises.open(file, 'r');
  try {
    const buf = Buffer.alloc(length);
    const { bytesRead } = await fd.read(buf, 0, length, start);
    return bytesRead === length ? buf : buf.subarray(0, bytesRead);
  } finally {
    await fd.close();
  }
}

// Half and bfloat16 have no typed array, so both are widened by hand. bf16 is
// just the top half of a float32, which is the shift below.
function toFloats(buf: Buffer, dtype: string): Float32Array {
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  if (dtype === 'F32') return new Float32Array(ab);
  if (dtype === 'F64') {
    const src = new Float64Array(ab);
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i];
    return out;
  }
  if (dtype === 'BF16') {
    const src = new Uint16Array(ab);
    const out = new Float32Array(src.length);
    const view = new DataView(out.buffer);
    // littleEndian must be explicit: DataView defaults to big-endian, which
    // silently byte-swaps the float32 and yields denormal garbage
    for (let i = 0; i < src.length; i++) view.setUint32(i * 4, src[i] << 16, true);
    return out;
  }
  if (dtype === 'F16') {
    const src = new Uint16Array(ab);
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) {
      const h = src[i];
      const exp = (h >> 10) & 0x1f;
      const frac = h & 0x3ff;
      let v: number;
      if (exp === 0) v = frac * 2 ** -24;
      else if (exp === 0x1f) v = frac === 0 ? Infinity : NaN;
      else v = (1 + frac / 1024) * 2 ** (exp - 15);
      out[i] = h & 0x8000 ? -v : v;
    }
    return out;
  }
  throw new Error(`cannot draw a ${dtype} tensor`);
}

// Rows and columns for the picture. A matrix is itself; a bias or a norm is
// laid out as a square-ish tile so a 448-long vector is not a one-pixel strip;
// anything with more axes keeps its first axis as rows and flattens the rest,
// which is the usual conv-kernel view (one kernel per row).
function shapeTo2D(shape: number[]): [number, number] {
  if (shape.length === 0) return [1, 1];
  const numel = shape.reduce((a, b) => a * b, 1);
  if (shape.length === 1) {
    const w = Math.max(1, Math.ceil(Math.sqrt(numel)));
    return [Math.max(1, Math.ceil(numel / w)), w];
  }
  if (shape.length === 2) return [Math.max(1, shape[0]), Math.max(1, shape[1])];
  return [Math.max(1, shape[0]), Math.max(1, Math.round(numel / Math.max(1, shape[0])))];
}

// Brightness range. Scaling by the true |max| makes a trained tensor look
// like flat noise: one outlier weight (and adapters always have a few) squashes
// everything else into a band a couple of grey levels wide. The 99.5th
// percentile of |v| is the useful picture -- the bulk of the weights fill the
// range and the outliers go white, which is where structure shows up. Found
// through a histogram rather than a sort: these tensors run to millions of
// values and the bin width is far finer than one grey level anyway.
const CLIP_PERCENTILE = 0.995;
const HIST_BINS = 4096;

function render(data: Float32Array, height: number, width: number, maxDim: number, robust: boolean) {
  const fit = Math.min(1, maxDim / Math.max(height, width));
  const outH = Math.max(1, Math.round(height * fit));
  const outW = Math.max(1, Math.round(width * fit));

  let absMax = 0;
  let nonfinite = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (Number.isFinite(v)) absMax = Math.max(absMax, Math.abs(v));
    else nonfinite++;
  }
  if (absMax === 0) absMax = 1;

  let span = absMax;
  let clipped = 0;
  if (robust) {
    const hist = new Uint32Array(HIST_BINS);
    let finite = 0;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (!Number.isFinite(v)) continue;
      finite++;
      hist[Math.min(HIST_BINS - 1, Math.floor((Math.abs(v) / absMax) * HIST_BINS))]++;
    }
    const target = finite * CLIP_PERCENTILE;
    let cum = 0;
    let bin = HIST_BINS - 1;
    for (let i = 0; i < HIST_BINS; i++) {
      cum += hist[i];
      if (cum >= target) {
        bin = i;
        break;
      }
    }
    // never let a sparse tensor pick a range of zero
    span = Math.max(((bin + 1) / HIST_BINS) * absMax, absMax / HIST_BINS);
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (Number.isFinite(v) && Math.abs(v) > span) clipped++;
    }
  }

  const out = new Uint8Array(outH * outW);
  for (let oy = 0; oy < outH; oy++) {
    const y0 = Math.floor((oy * height) / outH);
    const y1 = Math.max(y0 + 1, Math.floor(((oy + 1) * height) / outH));
    for (let ox = 0; ox < outW; ox++) {
      const x0 = Math.floor((ox * width) / outW);
      const x1 = Math.max(x0 + 1, Math.floor(((ox + 1) * width) / outW));
      let sum = 0;
      let n = 0;
      let bad = false;
      for (let y = y0; y < y1 && y < height; y++) {
        for (let x = x0; x < x1 && x < width; x++) {
          const v = data[y * width + x];
          if (Number.isFinite(v)) {
            sum += v;
            n++;
          } else {
            // a block holding a NaN is marked, not averaged over
            bad = true;
          }
        }
      }
      // mid gray is zero; black is a non-finite value
      const v = bad ? -Infinity : n ? sum / n : 0;
      out[oy * outW + ox] = Number.isFinite(v)
        ? Math.max(0, Math.min(255, Math.round(127.5 + 127.5 * (v / span))))
        : 0;
    }
  }
  return { out, outH, outW, absMax, span, clipped, nonfinite };
}

// The live tracker names tensors after the model (trainer.sd.named_parameters)
// while a checkpoint names them after the saved file, so the two rarely match
// exactly. Compare on the letters and digits that survive dropping the usual
// prefixes and separators.
const normalize = (name: string) =>
  name
    .toLowerCase()
    .replace(/^(diffusion_model|model|transformer|unet|text_encoder\d*|lora_unet|lora_text_encoder)\./, '')
    .replace(/[^a-z0-9]/g, '');

function findTensor(meta: Record<string, TensorMeta>, wanted: string): string | null {
  if (meta[wanted]) return wanted;
  const key = normalize(wanted);
  if (!key) return null;
  const names = Object.keys(meta).filter(n => n !== '__metadata__');
  return (
    names.find(n => normalize(n) === key) ??
    names.find(n => normalize(n).endsWith(key) || key.endsWith(normalize(n))) ??
    null
  );
}

async function checkpoints(folder: string) {
  const out: { step: number; file: string }[] = [];
  for (const entry of await fs.promises.readdir(folder)) {
    const m = STEP_RE.exec(entry);
    if (m) out.push({ step: Number(m[1]), file: path.join(folder, entry) });
  }
  return out.sort((a, b) => a.step - b.step);
}

export async function GET(request: NextRequest, { params }: { params: { jobID: string } }) {
  const { jobID } = await params;
  const query = new URL(request.url).searchParams;
  const wanted = query.get('tensor');
  if (!wanted) return NextResponse.json({ error: 'tensor is required' }, { status: 400 });

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);

  let saves: { step: number; file: string }[];
  try {
    saves = await checkpoints(jobFolder);
  } catch {
    return NextResponse.json({ error: `No checkpoint folder for ${job.name}` }, { status: 404 });
  }
  if (!saves.length) return NextResponse.json({ error: 'This job has no numbered checkpoints' }, { status: 404 });

  // The step comes from the plotted series, which may be a training step with no
  // save of its own: use the last checkpoint at or before it, since that is the
  // weights the run actually had at that point.
  const requested = Number(query.get('step'));
  const wanted_step = Number.isFinite(requested) && requested > 0 ? requested : null;
  const save =
    wanted_step == null
      ? saves[saves.length - 1]
      : (Array.from(saves).reverse().find(s => s.step <= wanted_step) ?? saves[0]);

  const maxDim = Math.max(16, Math.min(MAX_DIM, Number(query.get('dim')) || DEFAULT_DIM));

  let meta: Record<string, TensorMeta>;
  let dataStart: number;
  try {
    ({ meta, dataStart } = await readHeader(save.file));
  } catch (e) {
    return NextResponse.json({ error: `Could not read ${path.basename(save.file)}: ${(e as Error).message}` }, { status: 500 });
  }

  const key = findTensor(meta, wanted);
  if (!key) {
    return NextResponse.json(
      { error: `${wanted} is not in ${path.basename(save.file)}`, step: save.step },
      { status: 404 },
    );
  }

  const info = meta[key];
  const [begin, end] = info.data_offsets;
  if (end <= begin) return NextResponse.json({ error: `${key} is empty` }, { status: 404 });

  let data: Float32Array;
  try {
    data = toFloats(await readRange(save.file, dataStart + begin, end - begin), info.dtype);
  } catch (e) {
    return NextResponse.json({ error: (e as Error).message }, { status: 422 });
  }

  const [height, width] = shapeTo2D(info.shape);
  if (data.length < height * width) {
    return NextResponse.json({ error: `${key} is shorter than its shape claims` }, { status: 500 });
  }
  const { out, outH, outW, absMax, span, clipped, nonfinite } = render(
    data.subarray(0, height * width),
    height,
    width,
    maxDim,
    query.get('scale') !== 'full',
  );

  // a plain ArrayBuffer: Buffer.toUint8Array() is too new for the Node this
  // server runs on, and a Uint8Array is not a BodyInit the types accept
  return new NextResponse(out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength), {
    headers: {
      'Content-Type': 'application/octet-stream',
      'Cache-Control': 'no-store',
      'X-Tensor-Width': String(outW),
      'X-Tensor-Height': String(outH),
      'X-Tensor-Shape': JSON.stringify(info.shape),
      'X-Tensor-Dtype': info.dtype,
      'X-Tensor-Key': key,
      'X-Tensor-File': path.basename(save.file),
      'X-Tensor-Step': String(save.step),
      'X-Tensor-Absmax': absMax.toExponential(3),
      'X-Tensor-Span': span.toExponential(3),
      'X-Tensor-Clipped': String(clipped),
      'X-Tensor-Nonfinite': String(nonfinite),
    },
  });
}
