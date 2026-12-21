'use client';

import { useEffect, useState } from 'react';
import { ArrowUp, Bot, BookOpen, ChevronDown, GitBranch, Paperclip, Sparkles } from 'lucide-react';
import { Shell } from '@/components/shell';
import { getRepositories } from '@/lib/repositories';

const prompts = ['Where is authentication handled?', 'Explain the checkout flow', 'Find risky dependencies'];

export default function Chat() {
  const [question, setQuestion] = useState('');
  const [repositoryCount, setRepositoryCount] = useState<number | null>(null);

  useEffect(() => {
    void getRepositories().then((repositories) => setRepositoryCount(repositories.length)).catch(() => setRepositoryCount(null));
  }, []);

  return <Shell title="Code chat" subtitle="Ask questions about your repositories and get answers grounded in your code.">
    <div className="mx-auto flex min-h-[620px] max-w-[900px] flex-col overflow-hidden rounded-2xl border border-line bg-white shadow-card">
      <div className="flex items-center justify-between border-b border-line px-5 py-4"><div className="flex items-center gap-3"><span className="grid h-9 w-9 place-items-center rounded-xl bg-violet/10 text-violet"><Bot size={18}/></span><div><p className="text-xs font-semibold">Codebase assistant</p><p className="mt-1 text-[10px] text-muted">{repositoryCount === null ? 'Repository count unavailable' : `Connected to ${repositoryCount} ${repositoryCount === 1 ? 'repository' : 'repositories'}`}</p></div></div><button className="flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-[11px]"><GitBranch size={13}/>All repositories<ChevronDown size={12}/></button></div>
      <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center"><span className="grid h-14 w-14 place-items-center rounded-2xl bg-violet/10 text-violet"><Sparkles size={25}/></span><h2 className="mt-5 text-xl font-bold">Your codebase has answers.</h2><p className="mt-2 max-w-md text-xs leading-5 text-muted">Ask anything about your code. DevPilot can search connected repositories when the code chat backend is available.</p><div className="mt-7 grid w-full max-w-[620px] gap-2 sm:grid-cols-3">{prompts.map((prompt) => <button key={prompt} onClick={() => setQuestion(prompt)} className="rounded-xl border border-line p-3 text-left text-[11px] font-medium text-slate-600 hover:border-violet/40 hover:bg-violet/5"><BookOpen size={14} className="mb-2 text-violet"/>{prompt}</button>)}</div><p className="mt-8 text-[10px] text-slate-400">Ask questions against connected repositories.</p></div>
      <div className="border-t border-line p-4"><div className="rounded-xl border border-line p-3 focus-within:border-violet/50"><textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question about your codebase..." className="min-h-[55px] w-full resize-none bg-transparent text-xs outline-none"/><div className="flex justify-between"><button aria-label="Attach file" className="grid h-8 w-8 place-items-center text-slate-400"><Paperclip size={15}/></button><button disabled className="flex items-center gap-2 rounded-lg bg-violet px-3.5 py-2 text-[11px] font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"><ArrowUp size={13}/>Ask DevPilot</button></div></div><p className="mt-2 text-center text-[9px] text-slate-400">Code chat is not connected to a backend yet.</p></div>
    </div>
  </Shell>;
}
