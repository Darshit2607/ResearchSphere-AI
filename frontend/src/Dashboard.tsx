import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Boxes,
  FileText,
  Files,
  FolderOpen,
  Layers3,
  MessageCircle,
  MessagesSquare,
  Plus,
  Upload,
} from 'lucide-react'
import { type DashboardData, type Doc, formatDate } from './api'
import { useResource, Skeleton, ProblemBox, Empty, Badge, Preview } from './ui'
import { Sphere } from './Sphere'

export default function Dashboard({ revision }: { revision: number }) {
  const { data, error, reload } = useResource<DashboardData>(
    '/dashboard',
    revision,
    true,
  )
  const [preview, setPreview] = useState<Doc>()
  const metrics = [
    { key: 'documents', label: 'Documents', icon: Files, tone: 'green' },
    { key: 'chunks', label: 'Indexed chunks', icon: Layers3, tone: 'purple' },
    {
      key: 'conversations',
      label: 'Conversations',
      icon: MessagesSquare,
      tone: 'blue',
    },
    {
      key: 'questions',
      label: 'Questions asked',
      icon: MessageCircle,
      tone: 'amber',
    },
  ] as const
  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Dashboard</h1>
          <p>A live overview of your research workspace.</p>
        </div>
        <Link className="btn primary" to="/documents?upload=1">
          <Upload size={16} />
          Upload PDFs
        </Link>
      </div>
      <section className="hero">
        <div className="hero-copy">
          <div className="hero-label">
            <span className="tiny-line" />
            RESEARCH ASSISTANT
          </div>
          <h2>Explore your knowledge.</h2>
          <p>
            Ask questions across your PDFs and trace every
            <br className="desktop-break" /> answer back to its source.
          </p>
          <Link className="btn hero-btn" to="/chat">
            <Plus size={16} />
            Start a conversation
            <ArrowRight size={15} />
          </Link>
        </div>
        <Sphere />
      </section>
      {error && <ProblemBox error={error} reload={reload} />}
      <div className="metrics">
        {metrics.map(({ key, label, icon: Icon, tone }) => (
          <div className={'metric ' + tone} key={key}>
            <div className="metric-top">
              <div className="metric-icon">
                <Icon size={17} />
              </div>
              <span>{label}</span>
            </div>
            <strong>
              {data ? data[key].toLocaleString() : error ? '—' : <Skeleton />}
            </strong>
          </div>
        ))}
      </div>
      <div className="recent-grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <FolderOpen />
              Recent documents
            </h2>
            <Link className="text-link" to="/documents">
              View all <ArrowUpRight size={13} />
            </Link>
          </div>
          {!data ? (
            error ? (
              <p className="muted">Library unavailable</p>
            ) : (
              <Skeleton />
            )
          ) : data.recent_documents.length ? (
            data.recent_documents.map((d) => (
              <button
                className="record"
                key={d.id}
                onClick={() => setPreview(d)}
              >
                <FileText />
                <span>
                  <strong>{d.name}</strong>
                  <small>
                    {d.pages} pages · {formatDate(d.created_at)}
                  </small>
                </span>
                <Badge status={d.status} />
              </button>
            ))
          ) : (
            <Empty icon={BookOpen} title="Your library is ready">
              <Link to="/documents?upload=1">Upload a PDF</Link> to add your
              first source.
            </Empty>
          )}
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <MessagesSquare />
              Recent conversations
            </h2>
            <Link className="text-link" to="/history">
              View all <ArrowUpRight size={13} />
            </Link>
          </div>
          {!data ? (
            error ? (
              <p className="muted">Conversations unavailable</p>
            ) : (
              <Skeleton />
            )
          ) : data.recent_conversations.length ? (
            data.recent_conversations.map((c) => (
              <Link className="record" key={c.id} to={'/chat/' + c.id}>
                <MessageCircle />
                <span>
                  <strong>{c.title}</strong>
                  <small>{formatDate(c.updated_at)}</small>
                </span>
                <ArrowRight size={15} />
              </Link>
            ))
          ) : (
            <Empty icon={MessagesSquare} title="No conversations yet">
              <Link to="/chat">Start a chat</Link> to explore your documents.
            </Empty>
          )}
        </section>
      </div>
      <section className="pipeline panel">
        <div className="panel-heading">
          <h2>
            <Boxes />
            Processing status
          </h2>
        </div>
        <div className="statuses">
          {(['Ready', 'Processing', 'Pending', 'Failed'] as const).map((s) => (
            <div key={s}>
              <Badge status={s} />
              <b>{data ? data.statuses[s] : '—'}</b>
            </div>
          ))}
        </div>
      </section>
      {preview && <Preview {...preview} close={() => setPreview(undefined)} />}
    </>
  )
}
