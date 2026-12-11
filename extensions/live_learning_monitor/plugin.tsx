import LiveBatchPage from '@/components/LiveBatchPage';
import type { JobPluginInfo, JobPluginProps } from '@/extensions/jobPlugins';

export const AI_TOOLKIT_UI_PLUGIN: JobPluginInfo = {
  types: [
    'sd_trainer',
    'textual_inversion_trainer',
    'ui_trainer',
    'diffusion_trainer',
    'ultimate_slider_trainer',
    'image_reference_slider_trainer',
    'concept_slider',
    'concept_replacer',
  ],
  name: 'Live Batch',
};

export default function LiveLearningMonitorPlugin({ job }: JobPluginProps) {
  return <LiveBatchPage job={job} />;
}
