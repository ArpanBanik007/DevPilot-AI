'use client';

import { FormEvent, useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Code2, ExternalLink, FolderDown, GitBranch, GitFork, LoaderCircle, Plus, RefreshCw, Star } from 'lucide-react';
import { connectRepository, getRepositories, ingestRepository, IngestionResult, Repository } from '@/lib/repositories';

export function RepositoryManager({ compact = false }: { compact?: boolean }) {
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [repoUrl, setRepoUrl] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [ingestingId, setIngestingId] = useState<string | null>(null);
  const [ingestionResults, setIngestionResults] = useState<Record<string, IngestionResult>>({});
  const [ingestionErrors, setIngestionErrors] = useState<Record<string, string>>({});

  const totalStars = repositories.reduce((total, repository) => total + repository.stargazers_count, 0);
  const totalForks = repositories.reduce((total, repository) => total + repository.forks_count, 0);
  const totalOpenIssues = repositories.reduce((total, repository) => total + repository.open_issues_count, 0);

  async function refresh() {
    setError('');
    try { setRepositories(await getRepositories()); }
    catch (loadError) { setError(loadError instanceof Error ? loadError.message : 'Could not load repositories.'); }
    finally { setLoading(false); }
  }
  useEffect(() => { void refresh(); }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(''); setNotice('');
    let url: URL;
    try { url = new URL(repoUrl.trim()); } catch { setError('Enter a valid GitHub repository URL.'); return; }
    if (url.protocol !== 'https:' || !['github.com', 'www.github.com'].includes(url.hostname) || url.pathname.split('/').filter(Boolean).length !== 2) {
      setError('Use a public repository URL like https://github.com/owner/repository.'); return;
    }
    setSubmitting(true);
    try { await connectRepository(repoUrl.trim()); setRepoUrl(''); setNotice('Repository connected successfully.'); await refresh(); }
    catch (submitError) { setError(submitError instanceof Error ? submitError.message : 'Could not connect this repository.'); }
    finally { setSubmitting(false); }
  }

  async function handleIngest(repositoryId: string) {
    setIngestingId(repositoryId);
    setIngestionErrors((previous) => ({ ...previous, [repositoryId]: '' }));
    setIngestionResults((previous) => {
      const next = { ...previous };
      delete next[repositoryId];
      return next;
    });
    try {
      const result = await ingestRepository(repositoryId);
      setIngestionResults((previous) => ({ ...previous, [repositoryId]: result }));
    } catch (ingestionError) {
      setIngestionErrors((previous) => ({
        ...previous,
        [repositoryId]: ingestionError instanceof Error ? ingestionError.message : 'Could not load repository files.',
      }));
    } finally { setIngestingId(null); }
  }

  const visibleRepositories = repositories.slice(0, compact ? 3 : undefined);

  function indexingLabel(status?: string) {
    if (!status) return 'Status unavailable';
    const labels: Record<string, string> = {
      not_indexed: 'Not indexed',
      no_chunks: 'No supported files',
      ingesting: 'Processing',
      pending: 'Pending indexing',
      indexing: 'Indexing',
      indexed: 'Indexed',
      partially_indexed: 'Partially indexed',
      failed: 'Failed',
      ingestion_failed: 'Ingestion failed',
    };
    return labels[status] ?? 'Status unavailable';
  }

  function indexingTone(status?: string) {
    if (status === 'indexed') return 'bg-emerald-50 text-emerald-700';
    if (status === 'failed' || status === 'ingestion_failed') return 'bg-rose-50 text-rose-700';
    if (!status || status === 'not_indexed' || status === 'no_chunks') return 'bg-slate-100 text-slate-600';
    return 'bg-amber-50 text-amber-800';
  }

  return <section className="overflow-hidden rounded-2xl border border-line bg-white shadow-card">
    {compact && <div className="grid grid-cols-2 gap-3 border-b border-line p-4 sm:grid-cols-4">
      {[
        ['Connected repositories', repositories.length],
        ['Total stars', totalStars],
        ['Total forks', totalForks],
        ['Open issues', totalOpenIssues],
      ].map(([label, value]) => <div key={label} className="rounded-xl bg-slate-50 p-3"><p className="text-[10px] text-muted">{label}</p><p className="mt-1 text-xl font-bold">{loading ? 'Loading' : error && repositories.length === 0 ? 'Unavailable' : Number(value).toLocaleString()}</p></div>)}
    </div>}
    {!compact && <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line p-5"><div><h2 className="text-sm font-bold">Connected repositories</h2><p className="mt-1 text-[11px] text-muted">Public GitHub repositories in your workspace</p></div><button type="button" onClick={() => { setLoading(true); void refresh(); }} disabled={loading} className="inline-flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-xs font-semibold disabled:opacity-60"><RefreshCw size={13} className={loading ? 'animate-spin' : ''}/>Refresh</button></div>}
    <form onSubmit={handleSubmit} className="flex flex-col gap-2 border-b border-line p-4 sm:flex-row sm:p-5"><label htmlFor={compact ? 'dashboard-repository-url' : 'repository-url'} className="sr-only">GitHub repository URL</label><input id={compact ? 'dashboard-repository-url' : 'repository-url'} type="url" value={repoUrl} onChange={(event) => setRepoUrl(event.target.value)} placeholder="https://github.com/owner/repository" className="min-w-0 flex-1 rounded-lg border border-line px-3 py-2.5 text-xs outline-none focus:border-violet/50"/><button type="submit" disabled={submitting || !repoUrl.trim()} className="inline-flex items-center justify-center gap-2 rounded-lg bg-violet px-4 py-2.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-60">{submitting ? <><LoaderCircle size={14} className="animate-spin"/>Connecting...</> : <><Plus size={14}/>Connect repository</>}</button></form>
    {error && <p role="alert" className="mx-4 mt-3 flex items-start gap-2 rounded-lg bg-rose-50 p-3 text-xs text-rose-700 sm:mx-5"><AlertCircle size={15} className="mt-0.5 shrink-0"/>{error}</p>}
    {notice && <p role="status" className="mx-4 mt-3 flex items-start gap-2 rounded-lg bg-emerald-50 p-3 text-xs text-emerald-700 sm:mx-5"><CheckCircle2 size={15} className="mt-0.5 shrink-0"/>{notice}</p>}
    {loading ? <div className="flex items-center justify-center gap-2 px-5 py-12 text-xs text-muted"><LoaderCircle size={16} className="animate-spin"/>Loading repositories...</div> : error && repositories.length === 0 ? <div className="py-8 text-center text-xs text-muted">Repository list is unavailable. Try refreshing.</div> : repositories.length === 0 ? <div className="px-5 py-12 text-center"><Code2 size={24} className="mx-auto text-slate-400"/><p className="mt-3 text-sm font-semibold">No repositories connected yet</p><p className="mt-1 text-xs text-muted">Paste a public GitHub repository URL above to get started.</p></div> : <div className="grid gap-3 p-3 sm:grid-cols-2">{visibleRepositories.map((repository) => {
      const result = ingestionResults[repository.id];
      const ingestionError = ingestionErrors[repository.id];
      const isIngesting = ingestingId === repository.id;
      const visibility = repository.visibility ?? (repository.private === undefined ? 'Visibility unavailable' : repository.private ? 'Private' : 'Public');
      return <article key={repository.id} className="rounded-xl border border-line p-4"><div className="flex items-start gap-3"><span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-blue-50 text-blue-700"><Code2 size={17}/></span><div className="min-w-0 flex-1"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="truncate text-xs font-bold">{repository.name}</h3><div className="flex flex-wrap gap-1.5"><span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-slate-100 px-2 py-1 text-[9px] font-semibold text-slate-700">{repository.connection_status === 'connected' ? 'Connected' : 'Connection unavailable'}</span><span className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-1 text-[9px] font-semibold ${indexingTone(repository.indexing_status)}`}>Index: {indexingLabel(repository.indexing_status)}</span></div></div><a href={repository.repo_url} target="_blank" rel="noreferrer" className="mt-1 inline-flex max-w-full items-center gap-1 truncate text-[10px] text-muted hover:text-violet">{repository.full_name}<ExternalLink size={11}/></a><p className="mt-2 min-h-8 text-[11px] leading-4 text-muted">{repository.description || 'No description provided.'}</p><div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 text-[10px] text-slate-500"><span>{visibility}</span><span>{repository.language || 'Language not specified'}</span><span className="inline-flex items-center gap-1"><Star size={11}/>{repository.stargazers_count}</span><span className="inline-flex items-center gap-1"><GitFork size={11}/>{repository.forks_count}</span><span>{repository.open_issues_count} issues</span><span className="inline-flex items-center gap-1"><GitBranch size={11}/>{repository.default_branch}</span></div><button type="button" onClick={() => void handleIngest(repository.id)} disabled={Boolean(ingestingId)} className="mt-4 inline-flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-[10px] font-semibold text-slate-700 disabled:opacity-60">{isIngesting ? <><LoaderCircle size={12} className="animate-spin"/>Loading files...</> : <><FolderDown size={12}/>{result ? 'Load files again' : 'Load repository files'}</>}</button>{ingestionError && <p role="alert" className="mt-2 text-[10px] text-rose-700">{ingestionError}</p>}{result && <p role="status" className="mt-2 text-[10px] leading-4 text-emerald-700">Loaded {result.files_included} of {result.total_files_found} files; {result.files_excluded} excluded. File contents were not saved.</p>}</div></div></article>;
    })}</div>}
  </section>;
}
