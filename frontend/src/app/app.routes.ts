import { ActivatedRouteSnapshot, Router, Routes } from '@angular/router';
import { inject } from '@angular/core';

/** /under-the-hood?trace=ID → /under-the-hood/journey?trace=ID (any other visit is let through). */
export function legacyTraceLink(route: ActivatedRouteSnapshot) {
  const trace = route.queryParamMap.get('trace');
  return trace ? inject(Router).createUrlTree(['/under-the-hood/journey'], { queryParams: { trace } }) : true;
}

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
  {
    // Part 2, Milestone 5: the Architecture Explorer (?component=ID selects a part, ?overlay=ID
    // lays one of this tab's recorded requests over the map). Links from Milestone 3
    // (/under-the-hood?trace=ID) are sent on to the journey page, so they keep working.
    path: 'under-the-hood',
    pathMatch: 'full',
    title: 'Under the Hood — Explainify',
    canActivate: [legacyTraceLink],
    loadComponent: () => import('./features/learn/explorer-page').then((m) => m.ExplorerPage),
  },
  {
    // Part 2, Milestone 4: one request's journey, from its execution trace (?trace=ID); without
    // a trace, this tab's recorded requests and the recording switch.
    path: 'under-the-hood/journey',
    title: 'Request journey — Explainify',
    loadComponent: () =>
      import('./features/under-the-hood/under-the-hood-page').then((m) => m.UnderTheHoodPage),
  },
  {
    // Part 2, Milestone 6: all 15 concepts, as five learning paths.
    path: 'under-the-hood/concepts',
    title: 'AI concepts — Explainify',
    loadComponent: () => import('./features/learn/concepts/concepts-page').then((m) => m.ConceptsPage),
  },
  {
    // A concept in four levels (?layer=understand|visualise|experiment|code) and a deep dive.
    path: 'under-the-hood/concepts/:conceptId',
    title: 'Concept — Explainify',
    loadComponent: () => import('./features/learn/concept-page').then((m) => m.ConceptPage),
  },
  {
    // Part 2, Milestone 5: one catalogued piece of source code, with its commit and blob hash.
    path: 'under-the-hood/code/:entryId',
    title: 'In our code — Explainify',
    loadComponent: () => import('./features/learn/code-page').then((m) => m.CodePage),
  },
  { path: '**', redirectTo: '' },
];
