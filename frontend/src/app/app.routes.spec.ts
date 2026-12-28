import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { legacyTraceLink } from './app.routes';

@Component({ template: '' })
class Blank {}

describe('Under the Hood routes', () => {
  async function go(url: string) {
    TestBed.configureTestingModule({
      providers: [
        provideRouter([
          { path: 'under-the-hood', pathMatch: 'full', canActivate: [legacyTraceLink], component: Blank },
          { path: 'under-the-hood/journey', component: Blank },
        ]),
      ],
    });
    const router = TestBed.inject(Router);
    await router.navigateByUrl(url);
    return router.url;
  }
  const ID = '0123456789abcdef0123456789abcdef';

  it('sends Milestone 3 trace links on to the journey page', async () => {
    expect(await go(`/under-the-hood?trace=${ID}`)).toBe(`/under-the-hood/journey?trace=${ID}`);
  });

  it('lets a plain visit through', async () => {
    expect(await go('/under-the-hood')).toBe('/under-the-hood');
  });
});
