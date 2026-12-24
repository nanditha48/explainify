import { Routes } from '@angular/router';

export const routes: Routes = [
  {
    path: '',
    title: 'Explainify — Understand anything. Your way.',
    loadComponent: () => import('./features/home/home-page').then((m) => m.HomePage),
  },
  {
    // The topic and style live in the URL (?topic=…&style=…) so a result can be bookmarked,
    // refreshed or shared, and the browser back button works naturally.
    path: 'explain',
    title: 'Explanation — Explainify',
    loadComponent: () =>
      import('./features/explanation/explanation-page').then((m) => m.ExplanationPage),
  },
  {
    // Phase 3: upload PDFs and ask questions about them (RAG). ?doc=ID selects a document.
    path: 'documents',
    title: 'Ask your PDF — Explainify',
    loadComponent: () => import('./features/documents/documents-page').then((m) => m.DocumentsPage),
  },
  {
    // Phase 5, Stage 4: what Explainify remembers about this browser, and controls to delete it.
    path: 'memory',
    title: 'Your memory — Explainify',
    loadComponent: () => import('./features/memory/memory-page').then((m) => m.MemoryPage),
  },
  { path: '**', redirectTo: '' },
];
