/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Express backend base URL, e.g. http://localhost:5001/api */
  readonly VITE_API_URL?: string;
  /** FastAPI ML service base URL, e.g. http://localhost:8000 */
  readonly VITE_ML_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
