import { HttpClient, HttpEventType } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, filter, map, throwError } from 'rxjs';
import {
  AskResponse,
  DocumentInfo,
  HistoryTurn,
  RetrievalMode,
  SearchResponse,
  UploadEvent,
} from '../models/document.model';
import { API_BASE, toUserError } from './http-explanation-api';

export interface AskOptions {
  mode?: RetrievalMode;
  history?: HistoryTurn[];
  diagnostics?: boolean;
  /** Phase 5, Stage 4: the server's conversation; its stored turns replace `history`. */
  conversationId?: string;
}

/**
 * HTTP client for /api/documents. Every failure becomes an Error with a learner-friendly message,
 * using the same toUserError() as explanations, because the backend uses one error shape.
 */
@Injectable({ providedIn: 'root' })
export class DocumentsApi {
  private readonly http = inject(HttpClient);
  private readonly base = `${API_BASE}/documents`;

  /**
   * Upload a PDF as multipart/form-data. `reportProgress` + `observe: 'events'` makes HttpClient
   * emit upload-progress events as bytes leave the browser (this needs the XHR backend: fetch()
   * cannot report upload progress, which is why app.config.ts doesn't use withFetch()).
   */
  upload(file: File): Observable<UploadEvent> {
    const form = new FormData();
    form.append('file', file, file.name);
    return this.http
      .post<DocumentInfo>(`${this.base}/upload`, form, { reportProgress: true, observe: 'events' })
      .pipe(
        map((event): UploadEvent | null => {
          if (event.type === HttpEventType.UploadProgress) {
            const percent = event.total ? Math.round((100 * event.loaded) / event.total) : 0;
            return { type: 'progress', percent };
          }
          if (event.type === HttpEventType.Response && event.body) {
            return { type: 'done', document: event.body };
          }
          return null; // Sent, ResponseHeader, DownloadProgress: not interesting here
        }),
        filter((e): e is UploadEvent => e !== null),
        catchError((err) => throwError(() => toUserError(err))),
      );
  }

  list(): Observable<DocumentInfo[]> {
    return this.http
      .get<DocumentInfo[]>(this.base)
      .pipe(catchError((e) => throwError(() => toUserError(e))));
  }

  /**
   * Ask a question. `history` (earlier turns, oldest first) lets the server rewrite follow-ups;
   * `mode` and `diagnostics` are for the retrieval lab only.
   */
  ask(documentId: number, question: string, options: AskOptions = {}): Observable<AskResponse> {
    const body: Record<string, unknown> = { question };
    if (options.mode) body['retrievalMode'] = options.mode;
    if (options.conversationId) body['conversationId'] = options.conversationId;
    else if (options.history?.length) body['history'] = options.history;
    if (options.diagnostics) body['diagnostics'] = true;
    return this.http
      .post<AskResponse>(`${this.base}/${documentId}/ask`, body)
      .pipe(catchError((e) => throwError(() => toUserError(e))));
  }

  /** Retrieval only, no LLM: what each mode would hand to the model (the comparison panel). */
  search(
    documentId: number,
    question: string,
    modes?: RetrievalMode[],
  ): Observable<SearchResponse> {
    const body = modes ? { question, modes } : { question };
    return this.http
      .post<SearchResponse>(`${this.base}/${documentId}/search`, body)
      .pipe(catchError((e) => throwError(() => toUserError(e))));
  }

  delete(documentId: number): Observable<void> {
    return this.http
      .delete<void>(`${this.base}/${documentId}`)
      .pipe(catchError((e) => throwError(() => toUserError(e))));
  }
}
