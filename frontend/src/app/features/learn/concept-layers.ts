/** The four levels of a concept page, in order (?layer= on the page; understand is the default). */
export type ConceptLayer = 'understand' | 'visualise' | 'experiment' | 'code';

export const LAYERS: readonly { id: ConceptLayer; label: string; icon: string; say: string }[] = [
  { id: 'understand', label: 'Understand', icon: '💡', say: 'What it is and why it matters' },
  { id: 'visualise', label: 'Visualise', icon: '👀', say: 'See it working' },
  { id: 'experiment', label: 'Experiment', icon: '🧪', say: 'Change it and watch' },
  { id: 'code', label: 'In Explainify', icon: '🛠️', say: 'The real code behind it' },
];
