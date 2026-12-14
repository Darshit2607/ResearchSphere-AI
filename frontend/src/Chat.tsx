import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Root, PhrasingContent } from 'mdast'
import { visit } from 'unist-util-visit'
import {
  ArrowUp,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  FileText,
  Layers3,
  LoaderCircle,
  MessageSquare,
  Sparkles,
  Square,
} from 'lucide-react'
import {
  api,
  type Chat,
  type Doc,
  type Message,
  type Source,
  errorText,
  streamAnswer,
  webLink,
} from './api'
import { Modal, ProblemBox, Skeleton, useResource } from './ui'
import SourceDetails from './SourceDetails'

// Turn validated references into controls at the Markdown text-node level.
// Code blocks and inline code keep their literal contents.
function citationLinks() {
  return (tree: Root) => {
    visit(tree, 'text', (node, index, parent) => {
      if (
        index === undefined ||
        !parent ||
        parent.type === 'link' ||
        !/\[\d+\]/.test(node.value)
      )
        return
      const parts: PhrasingContent[] = node.value
        .split(/(\[\d+\])/g)
        .filter(Boolean)
        .map((value) =>
          /^\[\d+\]$/.test(value)
            ? {
                type: 'link',
                url: '#source-' + value.slice(1, -1),
                children: [{ type: 'text', value }],
              }
            : { type: 'text', value },
        )
      parent.children.splice(index, 1, ...parts)
      return index + parts.length
    })
  }
}

export default function ChatWorkspace({
  id,
  changed,
  notify,
}: {
  id?: string
  changed: () => void
  notify: (s: string) => void
}) {
  const nav = useNavigate()
  const docs = useResource<Doc[]>('/documents', 0, true)
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(!!id)
  const [loadError, setLoadError] = useState('')
  const [reload, setReload] = useState(0)
  const [draft, setDraft] = useState('')
  const [pending, setPending] = useState('')
  const [status, setStatus] = useState('')
  const [scope, setScope] = useState<string[] | null>(() => {
    if (!id) return []
    try {
      const saved = JSON.parse(
        sessionStorage.getItem('rs-scope-' + id) || 'null',
      )
      return Array.isArray(saved) && saved.every((x) => typeof x === 'string')
        ? saved
        : null
    } catch {
      return null
    }
  })
  useEffect(() => {
    if (id) sessionStorage.setItem('rs-scope-' + id, JSON.stringify(scope))
  }, [id, scope])
  const [pick, setPick] = useState(false)
  const [source, setSource] = useState<Source>()
  const [failed, setFailed] = useState('')
  const active = useRef<{ controller: AbortController; token: string; question: string } | null>(null)
  const stopped = useRef<string | null>(null)
  const identity = useRef(id)
  const latest = useRef<HTMLDivElement>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    return () => {
      active.current?.controller.abort()
      active.current = null
    }
  }, [])
  useEffect(() => {
    if (!id) return
    let live = true
    setLoading(true)
    setLoadError('')
    api
      .get<Message[]>('/conversations/' + id + '/messages')
      .then((r) => {
        if (live) setMessages(r.data)
      })
      .catch((e) => {
        if (live) setLoadError(errorText(e))
      })
      .finally(() => {
        if (live) setLoading(false)
      })
    return () => {
      live = false
    }
  }, [id, reload])
  useEffect(() => {
    latest.current?.scrollIntoView({ block: 'nearest' })
  }, [messages, pending, status])
  const ready = (docs.data || []).filter((d) => d.status === 'Ready')
  const selected = ready.filter((d) => scope === null || scope.includes(d.id))
  function stop() {
    const turn = active.current
    if (!turn) return
    active.current = null
    stopped.current = turn.token
    turn.controller.abort()
    setPending('')
    setStatus('')
    setDraft((current) => current || turn.question)
    composer.current?.focus()
    notify('Response stopped.')
  }

  async function ask() {
    const question = draft.trim()
    if (!question || active.current || loading || loadError) return
    const abort = new AbortController()
    const turn = { controller: abort, token: crypto.randomUUID(), question }
    active.current = turn
    setFailed('')
    setPending(question)
    setStatus('Opening conversation')
    setDraft('')
    try {
      if (!identity.current) {
        const r = await api.post<Chat>(
          '/conversations',
          {},
          { signal: abort.signal },
        )
        if (active.current !== turn) return
        identity.current = r.data.id
        changed()
      }
      sessionStorage.setItem(
        'rs-scope-' + identity.current,
        JSON.stringify(scope),
      )
      const result = await streamAnswer(
        identity.current,
        question,
        scope,
        abort.signal,
        (label) => { if (active.current === turn) setStatus(label) },
        turn.token,
        stopped.current,
      )
      if (active.current !== turn) return
      stopped.current = null
      setMessages((prev) => [
        ...prev,
        {
          id: -result.id,
          role: 'user',
          content: question,
          citations: [],
          created_at: result.created_at,
        },
        result,
      ])
      changed()
      if (!id) nav('/chat/' + identity.current, { replace: true })
    } catch (e) {
      if (active.current === turn) {
        setDraft((current) => current || question)
        setFailed(errorText(e))
      }
    } finally {
      if (active.current === turn) {
        active.current = null
        setStatus('')
        setPending('')
      }
    }
  }
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text)
      notify('Answer copied.')
    } catch {
      notify('Clipboard access is unavailable.')
    }
  }
  return (
    <div className="chat-workspace">
      <div className="page-heading">
        <div>
          <h1>{id ? 'Conversation' : 'New chat'}</h1>
          <p>Research assistant</p>
        </div>
        <button
          className="btn"
          onClick={() => setPick(true)}
          disabled={!!pending}
        >
          <Layers3 size={16} />
          {scope === null ? 'All documents' : scope.length ? selected.length + ' selected' : 'Select documents'}
          <ChevronDown size={14} />
        </button>
      </div>
      {docs.error && <ProblemBox error={docs.error} reload={docs.reload} />}
      <div className="chat-window panel">
        <div className="messages">
          {loadError ? (
            <ProblemBox
              error={loadError}
              reload={() => setReload((n) => n + 1)}
            />
          ) : loading ? (
            <Skeleton />
          ) : !messages.length && !pending ? (
            <div className="chat-intro">
              <div className="assistant-symbol">
                <Sparkles />
              </div>
              <h2>{selected.length ? 'Ask your documents' : 'Start a conversation'}</h2>
              <p>
                {selected.length ? 'Choose a question or write your own.'
                  : 'Send a message, or select ready documents to ask about them.'}
              </p>
              {!ready.length ? (
                <Link className="btn" to="/documents?upload=1">
                  <FileText size={15} />
                  Upload PDFs
                </Link>
              ) : (
                selected.slice(0, 3).map((d) => (
                  <button
                    className="suggestion"
                    key={d.id}
                    onClick={() => {
                      setDraft('What are the main findings in ' + d.name + '?')
                      composer.current?.focus()
                    }}
                  >
                    <MessageSquare size={15} />
                    What are the main findings in {d.name}?
                  </button>
                ))
              )}
            </div>
          ) : null}
          {messages.map((m) => (
            <article key={m.id} className={'message ' + m.role}>
              <div className="message-label">
                {m.role === 'assistant' ? (
                  <>
                    <Sparkles size={14} />
                    ResearchSphere AI
                  </>
                ) : (
                  'You'
                )}
              </div>
              <div className="prose">
                <Markdown
                  remarkPlugins={[remarkGfm, citationLinks]}
                  components={{
                    img: () => null,
                    a: ({ href, children }) => {
                      const hit = m.citations.find(
                        (s) => href === '#source-' + s.ref,
                      )
                      return hit ? (
                        <button className="cite" onClick={() => setSource(hit)}>
                          {children}
                        </button>
                      ) : (
                        <span>{children}</span>
                      )
                    },
                  }}
                >
                  {m.content}
                </Markdown>
              </div>
              {m.role === 'assistant' && (
                <div className="source-footer">
                  {m.citations.map((s) => {
                    const link = webLink(s)
                    return link ? (
                      <a
                        className="source-chip"
                        key={s.ref}
                        href={link.href}
                        target="_blank"
                        rel="noopener noreferrer"
                        title={s.name}
                      >
                        <ExternalLink size={12} />[{s.ref}] {link.hostname}
                      </a>
                    ) : (
                      <button
                        className="source-chip"
                        key={s.ref}
                        onClick={() => setSource(s)}
                      >
                        <BookOpen size={12} />[{s.ref}] {s.name}
                        {s.page !== null && ' · p. ' + s.page}
                      </button>
                    )
                  })}
                  <button
                    className="icon"
                    aria-label="Copy answer"
                    onClick={() => copy(m.content)}
                  >
                    <Copy size={14} />
                  </button>
                </div>
              )}
            </article>
          ))}
          {pending && (
            <>
              <article className="message user">
                <div className="message-label">You</div>
                {pending}
              </article>
              <div className="generating" role="status">
                <LoaderCircle size={16} className="spin" />
                {status}…
              </div>
            </>
          )}
          <div ref={latest} />
        </div>
        {failed && (
          <div className="error-box" role="alert">
            {failed}
          </div>
        )}
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            ask()
          }}
        >
          <textarea
            ref={composer}
            rows={2}
            aria-label="Your question"
            maxLength={4000}
            placeholder="Ask about your documents or request a web search…"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === 'Enter' &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault()
                ask()
              }
            }}
          />
          {pending ? (
            <button
              className="send"
              type="button"
              aria-label="Stop generation"
              onClick={(e) => { e.preventDefault(); stop() }}
            >
              <Square size={15} />
            </button>
          ) : (
            <button
              className="send"
              disabled={
                !draft.trim() || loading || !!loadError
              }
              aria-label="Send question"
            >
              <ArrowUp size={18} />
            </button>
          )}
        </form>
      </div>
      {pick && (
        <Modal title="Search documents" close={() => setPick(false)}>
          <label className="choice">
            <input
              type="checkbox"
              checked={scope === null}
              onChange={() => setScope(scope === null ? [] : null)}
            />
            All ready documents
          </label>
          {ready.map((d) => (
            <label className="choice" key={d.id}>
              <input
                type="checkbox"
                checked={scope === null || scope.includes(d.id)}
                onChange={(e) => {
                  const ids = scope ?? ready.map((x) => x.id)
                  setScope(
                    e.target.checked
                      ? [...ids, d.id]
                      : ids.filter((x) => x !== d.id),
                  )
                }}
              />
              {d.name}
            </label>
          ))}
          <div className="dialog-actions">
            <button
              className="btn primary"
              onClick={() => setPick(false)}
            >
              <Check size={15} />
              Done
            </button>
          </div>
        </Modal>
      )}
      {source && (
        <SourceDetails source={source} close={() => setSource(undefined)} />
      )}
    </div>
  )
}
