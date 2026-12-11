import JobInsights from '@/components/JobInsights';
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
  name: 'Insights',
};

export default function TrainingInsightsPlugin({ job }: JobPluginProps) {
  return <JobInsights job={job} />;
}
