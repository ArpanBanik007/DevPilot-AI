"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, CheckCircle2, CircleAlert, LoaderCircle, RefreshCw } from "lucide-react";

interface HealthResponse {
  status: string;
  message: string;
}

export default function HealthTestPage() {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const checkBackend = useCallback(async () => {
    setLoading(true);
    setError("");
    setData(null);

    const apiUrl = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
    if (!apiUrl) {
      setError("NEXT_PUBLIC_API_URL is not set. Add it to frontend/.env.local and restart Next.js.");
      setLoading(false);
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/api/v1/health`, { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`Backend returned HTTP ${response.status} ${response.statusText}`);
      }
      setData((await response.json()) as HealthResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong while checking the backend.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void checkBackend();
  }, [checkBackend]);

  return (
    <main className="flex min-h-screen items-center justify-center bg-canvas p-6">
      <section className="w-full max-w-lg rounded-2xl border border-line bg-white p-7 shadow-card sm:p-9">
        <div className="mb-6 flex h-11 w-11 items-center justify-center rounded-xl bg-violet/10 text-violet">
          <Activity size={21} />
        </div>
        <p className="text-xs font-semibold uppercase tracking-[.14em] text-violet">DeveloperPilot AI</p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight">Backend connection</h1>
        <p className="mt-2 text-sm text-muted">Checking the FastAPI health endpoint at <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">/api/v1/health</code>.</p>

        <div aria-live="polite" className="mt-7 rounded-xl border border-line bg-slate-50 p-4">
          {loading && <p className="flex items-center gap-2 text-sm text-slate-600"><LoaderCircle className="animate-spin" size={17} />Checking backend connection…</p>}
          {!loading && data && <div className="flex items-start gap-3 text-emerald-700"><CheckCircle2 className="mt-0.5 shrink-0" size={19} /><div><p className="text-sm font-semibold">Connection successful · {data.status}</p><p className="mt-1 text-sm">{data.message}</p></div></div>}
          {!loading && error && <div className="flex items-start gap-3 text-rose-700"><CircleAlert className="mt-0.5 shrink-0" size={19} /><div><p className="text-sm font-semibold">Connection failed</p><p className="mt-1 break-words text-sm">{error}</p><p className="mt-2 text-xs text-muted">Confirm the FastAPI server is running on port 8000 and that its CORS settings allow http://localhost:3000.</p></div></div>}
        </div>

        <button onClick={() => void checkBackend()} disabled={loading} className="mt-5 inline-flex items-center gap-2 rounded-lg bg-violet px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-violet/90 disabled:cursor-not-allowed disabled:opacity-60">
          <RefreshCw size={15} className={loading ? "animate-spin" : ""} />
          {loading ? "Checking…" : "Check again"}
        </button>
      </section>
    </main>
  );
}
