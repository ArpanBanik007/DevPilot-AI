'use client';

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  Bot,
  CheckCircle2,
  CircleHelp,
  Code2,
  FileSearch2,
  GitBranch,
  Info,
  LoaderCircle,
  MessageSquareText,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import { SourceCitation, SourceCitations } from '@/components/source-citations';
import { askRepositoryQuestion, getRepositories, Repository } from '@/lib/repositories';

type ChatMessage = {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  citations?: SourceCitation[];
};

export type ChatNoticeKind = 'error' | 'insufficient-evidence';

const starterQuestions = [
  {
    icon: Code2,
    title: 'Explain JWT authentication in this repository',
    detail: 'Trace token creation and validation.',
  },
  {
    icon: FileSearch2,
    title: 'How does the authentication middleware work?',
    detail: 'Follow a request through the code.',
  },
  {
    icon: GitBranch,
    title: 'Where is the database connection configured?',
    detail: 'Find the setup and its callers.',
  },
];

function ChatNotice({ kind }: { kind: ChatNoticeKind }) {
  const content = {
    error: {
      Icon: AlertCircle,
      title: 'Could not get an answer',
      body: 'The chat request did not complete. Please try again.',
      style: 'border-rose-200 bg-rose-50 text-rose-700',
    },
    'insufficient-evidence': {
      Icon: CircleHelp,
      title: 'Not enough repository evidence',
      body: 'The available source context does not establish an answer.',
      style: 'border-amber-200 bg-amber-50 text-amber-800',
    },
  }[kind];

  return (
    <div className={`mx-auto mt-5 flex w-full max-w-2xl gap-3 rounded-xl border p-4 ${content.style}`} role="status">
      <content.Icon size={17} className="mt-0.5 shrink-0" aria-hidden="true" />
      <div>
        <p className="text-xs font-semibold">{content.title}</p>
        <p className="mt-1 text-xs leading-5 opacity-85">{content.body}</p>
      </div>
    </div>
  );
}

export function ChatWorkspace() {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [selectedRepositoryId, setSelectedRepositoryId] = useState('');
  const [isLoadingRepositories, setIsLoadingRepositories] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [repositoryError, setRepositoryError] = useState<string | null>(null);
  const [notice, setNotice] = useState<ChatNoticeKind | null>(null);
  const messageNumber = useRef(0);
  const sendingRef = useRef(false);
  const messageEnd = useRef<HTMLDivElement | null>(null);
  const selectedRepository = repositories.find((repository) => repository.id === selectedRepositoryId);

  function indexingLabel(status: string) {
    return status.replaceAll('_', ' ');
  }

  useEffect(() => {
    messageEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isSending, notice]);

  useEffect(() => {
    let active = true;
    getRepositories()
      .then((items) => {
        if (!active) return;
        setRepositories(items);
        setSelectedRepositoryId((current) => current || items[0]?.id || '');
      })
      .catch((error: unknown) => {
        if (active) setRepositoryError(error instanceof Error ? error.message : 'Could not load repositories.');
      })
      .finally(() => {
        if (active) setIsLoadingRepositories(false);
      });
    return () => { active = false; };
  }, []);

  async function sendQuestion(value = question) {
    const trimmed = value.trim();
    if (!trimmed || !selectedRepositoryId || sendingRef.current) return;

    sendingRef.current = true;
    setMessages((current) => [
      ...current,
      { id: messageNumber.current++, role: 'user', content: trimmed },
    ]);
    setQuestion('');
    setNotice(null);
    setIsSending(true);
    try {
      const response = await askRepositoryQuestion({
        repository_id: selectedRepositoryId,
        question: trimmed,
        top_k: 5,
      });
      setMessages((current) => [
        ...current,
        {
          id: messageNumber.current++,
          role: 'assistant',
          content: response.answer,
          citations: response.citations,
        },
      ]);
      setNotice(response.status === 'abstained' ? 'insufficient-evidence' : null);
    } catch (error) {
      setNotice('error');
      setMessages((current) => [
        ...current,
        {
          id: messageNumber.current++,
          role: 'assistant',
          content: error instanceof Error ? error.message : 'The chat request did not complete.',
        },
      ]);
    } finally {
      sendingRef.current = false;
      setIsSending(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    sendQuestion();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      sendQuestion();
    }
  }

  function clearConversation() {
    if (sendingRef.current) return;
    setMessages([]);
    setQuestion('');
    setNotice(null);
  }

  return (
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_280px]">
      <section className="flex h-[calc(100dvh-15.5rem)] min-h-[540px] max-h-[880px] min-w-0 flex-col overflow-hidden rounded-2xl border border-line bg-white shadow-card sm:rounded-3xl">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3.5 sm:px-6 sm:py-4">
          <div className="flex min-w-0 items-center gap-3">
            <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-violet/10 text-violet">
              <Bot size={19} aria-hidden="true" />
            </span>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-ink">DeveloperPilot AI</p>
              <p className="mt-0.5 truncate text-[11px] text-muted">
                {selectedRepository
                  ? `${selectedRepository.full_name} · ${selectedRepository.default_branch} · ${selectedRepository.indexing_status ? indexingLabel(selectedRepository.indexing_status) : 'index status unavailable'}`
                  : isLoadingRepositories ? 'Loading connected repositories...' : repositoryError ? 'Could not load repositories' : 'No repository connected'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-[10px] font-semibold text-emerald-700">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" /> RAG chat
            </span>
            {messages.length > 0 && (
              <button
                type="button"
                onClick={clearConversation}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-[11px] font-medium text-muted transition hover:bg-slate-50 hover:text-ink"
              >
                <RotateCcw size={13} aria-hidden="true" />
                <span className="hidden sm:inline">New chat</span>
              </button>
            )}
          </div>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-7 sm:py-8" role="log" aria-live="polite" aria-relevant="additions text">
          {messages.length === 0 ? (
            <div className="mx-auto flex min-h-full max-w-3xl flex-col justify-center py-5">
              <div className="mb-5 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.15em] text-violet">
                <Sparkles size={14} aria-hidden="true" /> Understand your codebase
              </div>
              <h2 className="max-w-2xl text-3xl font-bold leading-tight tracking-[-0.045em] text-ink sm:text-[40px]">
                Your repository has answers.
              </h2>
              <p className="mt-3 max-w-xl text-sm leading-6 text-muted sm:text-[15px]">
                Ask about architecture, authentication, or a specific part of your code. Grounded responses can include source paths and line references.
              </p>

              <div className="mt-8 grid gap-3 md:grid-cols-3">
                {starterQuestions.map(({ icon: Icon, title, detail }) => (
                  <button
                    key={title}
                    type="button"
                    onClick={() => setQuestion(title)}
                    className="group rounded-xl border border-line bg-white p-4 text-left transition hover:-translate-y-0.5 hover:border-violet/35 hover:bg-violet/[0.025] hover:shadow-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet/50"
                  >
                    <span className="mb-3 grid h-8 w-8 place-items-center rounded-lg bg-violet/10 text-violet transition group-hover:bg-violet group-hover:text-white">
                      <Icon size={15} aria-hidden="true" />
                    </span>
                    <span className="block text-xs font-semibold leading-5 text-ink">{title}</span>
                    <span className="mt-1.5 block text-[11px] leading-4 text-muted">{detail}</span>
                    <ArrowDown size={13} className="mt-3 text-slate-300 transition group-hover:translate-y-0.5 group-hover:text-violet" aria-hidden="true" />
                  </button>
                ))}
              </div>
              <p className="mt-6 flex items-center gap-2 text-[11px] text-muted">
                <CheckCircle2 size={14} className="text-emerald-500" aria-hidden="true" />
                Answers are designed to stay grounded in repository evidence.
              </p>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl py-1">
              {messages.map((message) => (
                <article key={message.id} className={`mb-7 flex gap-3 sm:gap-4 ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  {message.role === 'assistant' && (
                    <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-violet/10 text-violet">
                      <Bot size={16} aria-hidden="true" />
                    </span>
                  )}
                  <div className={`max-w-[88%] sm:max-w-[80%] ${message.role === 'user' ? 'rounded-2xl rounded-tr-md bg-violet px-4 py-3 text-white' : 'min-w-0 flex-1 pt-1'}`}>
                    <p className={`mb-1.5 text-[10px] font-semibold ${message.role === 'user' ? 'text-white/75' : 'text-muted'}`}>
                      {message.role === 'user' ? 'You' : 'DeveloperPilot AI'}
                    </p>
                    <p className="whitespace-pre-wrap break-words text-[13px] leading-6">{message.content}</p>
                    {message.role === 'assistant' && message.citations && (
                      <SourceCitations citations={message.citations} />
                    )}
                  </div>
                </article>
              ))}
              {isSending && (
                <div className="flex items-start gap-3 text-muted" role="status">
                  <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-violet/10 text-violet">
                    <Bot size={16} aria-hidden="true" />
                  </span>
                  <div className="pt-1">
                    <p className="mb-2 text-[10px] font-semibold">Searching repository and generating answer</p>
                    <div className="flex items-center gap-2 text-xs">
                      <LoaderCircle size={14} className="animate-spin text-violet" aria-hidden="true" />
                      Retrieving code evidence...
                    </div>
                  </div>
                </div>
              )}
              {notice && <ChatNotice kind={notice} />}
              <div ref={messageEnd} />
            </div>
          )}
        </div>

        <div className="border-t border-line bg-white p-3 sm:p-4">
          <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
            <div className="rounded-2xl border border-line bg-white p-2 transition focus-within:border-violet/40 focus-within:ring-4 focus-within:ring-violet/[0.06]">
              <label className="sr-only" htmlFor="repository-question">Your repository question</label>
              <textarea
                id="repository-question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask a question about your repository..."
                rows={2}
                maxLength={4000}
                disabled={isLoadingRepositories || repositories.length === 0 || isSending}
                className="max-h-36 min-h-[58px] w-full resize-y bg-transparent px-2.5 py-2 text-sm leading-6 text-ink outline-none placeholder:text-slate-400"
              />
              <div className="flex items-center justify-between gap-2 px-1 pb-0.5">
                <p className="hidden text-[10px] text-muted sm:block">
                  <kbd className="rounded border border-line bg-slate-50 px-1 py-0.5 font-sans">Enter</kbd> to send <span className="mx-1 text-slate-300">·</span> <kbd className="rounded border border-line bg-slate-50 px-1 py-0.5 font-sans">Shift + Enter</kbd> for a new line
                </p>
                <p className="truncate text-[10px] text-muted sm:hidden">Enter sends - Shift+Enter adds a line</p>
                <button
                  type="submit"
                  disabled={!question.trim() || !selectedRepositoryId || isLoadingRepositories || isSending}
                  className="inline-flex shrink-0 items-center gap-2 rounded-xl bg-violet px-3.5 py-2.5 text-xs font-semibold text-white shadow-sm transition hover:bg-violet/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet/50 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 disabled:shadow-none"
                >
                  {isSending ? <LoaderCircle size={15} className="animate-spin" aria-hidden="true" /> : <ArrowUp size={15} aria-hidden="true" />}
                  <span>{isSending ? 'Thinking' : 'Send'}</span>
                </button>
              </div>
            </div>
            <p className="mt-2 text-center text-[10px] text-slate-400">
              Answers come from the selected repository through DeveloperPilot&apos;s retrieval pipeline.
            </p>
          </form>
        </div>
      </section>

      <aside className="space-y-4">
        <section className="rounded-2xl border border-line bg-white p-5 shadow-card">
          <div className="mb-4 flex items-center gap-2.5">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-violet/10 text-violet">
              <MessageSquareText size={15} aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xs font-bold text-ink">Repository context</h2>
              <p className="mt-0.5 text-[10px] text-muted">Choose a connected codebase</p>
            </div>
          </div>
          <div className="rounded-xl border border-dashed border-line bg-slate-50/70 p-3.5">
            <label className="mb-1.5 block text-[10px] font-semibold text-muted" htmlFor="chat-repository">Repository</label>
            <select
              id="chat-repository"
              value={selectedRepositoryId}
              onChange={(event) => setSelectedRepositoryId(event.target.value)}
              disabled={isLoadingRepositories || repositories.length === 0 || isSending}
              className="w-full rounded-lg border border-line bg-white px-2.5 py-2 text-xs text-ink outline-none focus:border-violet/40 focus:ring-2 focus:ring-violet/10 disabled:bg-slate-100"
            >
              {isLoadingRepositories && <option value="">Loading repositories...</option>}
              {!isLoadingRepositories && repositories.length === 0 && <option value="">No repository connected</option>}
              {repositories.map((repository) => (
                <option key={repository.id} value={repository.id}>{repository.full_name}</option>
              ))}
            </select>
            {repositoryError ? (
              <p className="mt-2 text-[11px] leading-5 text-rose-700">{repositoryError}</p>
            ) : (
              <p className="mt-2 text-[11px] leading-5 text-muted">Questions are scoped to this repository. The backend validates access and evidence.</p>
            )}
          </div>
        </section>

        <section className="rounded-2xl border border-line bg-white p-5 shadow-card">
          <div className="mb-4 flex items-center gap-2">
            <Sparkles size={15} className="text-violet" aria-hidden="true" />
            <h2 className="text-xs font-bold text-ink">Grounded answers</h2>
          </div>
          <ul className="space-y-3.5">
            {[
              ['Search code', 'Find relevant files and symbols.'],
              ['Use evidence', 'Build context from retrieved source.'],
              ['Show sources', 'Display validated file and line citations.'],
            ].map(([title, description], index) => (
              <li key={title} className="flex gap-3">
                <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-violet/10 text-[10px] font-bold text-violet">{index + 1}</span>
                <div>
                  <p className="text-[11px] font-semibold text-ink">{title}</p>
                  <p className="mt-0.5 text-[10px] leading-4 text-muted">{description}</p>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <div className="rounded-xl border border-violet/15 bg-violet/[0.035] p-4">
          <p className="flex items-center gap-2 text-[11px] font-semibold text-violet">
            <Info size={14} aria-hidden="true" /> Grounded responses
          </p>
          <p className="mt-2 text-[10px] leading-5 text-slate-600">
            The API retrieves repository evidence and returns validated source citations with its answer.
          </p>
        </div>
      </aside>
    </div>
  );
}
