/**
 * Minimal fetch helpers shared by the backend (Express) and ML (FastAPI) clients.
 * Base URLs come from Vite env vars so a deployed build can point elsewhere.
 */

export const BACKEND_API_URL: string =
  import.meta.env.VITE_API_URL ?? 'http://localhost:5001/api';

export const ML_API_URL: string =
  import.meta.env.VITE_ML_API_URL ?? 'http://localhost:8000';

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** fetch() + JSON + timeout. Throws ApiError on non-2xx, Error on network failure/timeout. */
export async function requestJson<T>(
  url: string,
  init: RequestInit = {},
  timeoutMs = 8000
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        ...(init.body ? { 'Content-Type': 'application/json' } : {}),
        ...init.headers
      }
    });
    const text = await res.text();
    const body = text ? JSON.parse(text) : null;
    if (!res.ok) {
      const message =
        (body && (body.message || body.detail)) || `${res.status} ${res.statusText}`;
      throw new ApiError(res.status, typeof message === 'string' ? message : JSON.stringify(message));
    }
    return body as T;
  } finally {
    clearTimeout(timer);
  }
}
