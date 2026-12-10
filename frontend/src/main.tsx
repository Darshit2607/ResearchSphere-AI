import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  BrowserRouter,
  Link,
  NavLink,
  Route,
  Routes,
  useLocation,
  useParams,
} from 'react-router-dom'
import {
  ChevronRight,
  CircleDot,
  FolderClosed,
  GitCompareArrows,
  TextSearch,
  History as HistoryIcon,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Moon,
  PanelLeft,
  Settings2,
  SquarePen,
  Sun,
  X,
} from 'lucide-react'
import '@fontsource-variable/dm-sans'
import Dashboard from './Dashboard'
import Documents from './Documents'
import History from './History'
import { type Chat, type Config } from './api'
import { useResource, Skeleton, ProblemBox } from './ui'
import './style.css'
import Intelligence from './Intelligence'

const ChatWorkspace = lazy(() => import('./Chat'))

const navItems = [
  { to: '/', name: 'Dashboard', icon: LayoutDashboard },
  { to: '/chat', name: 'New chat', icon: SquarePen },
  { to: '/documents', name: 'Documents', icon: FolderClosed },
  { to: '/summaries', name: 'Summaries', icon: TextSearch },
  { to: '/compare', name: 'Compare documents', icon: GitCompareArrows },
  { to: '/history', name: 'Conversation history', icon: HistoryIcon },
]
function Settings({ light, toggle }: { light: boolean; toggle: () => void }) {
  const config = useResource<Config>('/settings')
  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Settings</h1>
          <p>Appearance and local research configuration.</p>
        </div>
      </div>
      <section className="panel settings">
        <div className="panel-heading">
          <h2>Appearance</h2>
        </div>
        <div className="setting">
          <span>Workspace theme</span>
          <button onClick={toggle} className="btn">
            {light ? <Sun size={16} /> : <Moon size={16} />}{' '}
            {light ? 'Light' : 'Dark'} · Switch theme
          </button>
        </div>
      </section>
      <section className="panel settings">
        <div className="panel-heading">
          <h2>Research configuration</h2>
        </div>
        {config.error ? (
          <ProblemBox error={config.error} reload={config.reload} />
        ) : config.data ? (
          <>
            {Object.entries({
              'Language model': config.data.model,
              'Groq API key': config.data.groq_configured
                ? 'Configured'
                : 'Missing',
              'Embedding model': config.data.embedding,
              'Chunk size': config.data.chunk_size + ' characters',
              'Chunk overlap': config.data.overlap + ' characters',
              'Retrieved chunks': config.data.top_k,
              'Maximum cosine distance': config.data.max_distance,
              'Evidence character budget': config.data.context_chars,
              'MMR relevance weight': config.data.mmr_lambda,
              'PDF size limit': config.data.max_upload_mb + ' MB',
            }).map(([k, v]) => (
              <div className="setting" key={k}>
                <span>{k}</span>
                <strong>{v}</strong>
              </div>
            ))}
            <p className="settings-note">
              Edit <code>backend/.env</code> and restart the API to change these
              values.
            </p>
          </>
        ) : (
          <Skeleton />
        )}
      </section>
    </>
  )
}
function ChatRoute(props: {
  changed: () => void
  notify: (s: string) => void
}) {
  const { id } = useParams()
  return (
    <Suspense fallback={<Skeleton />}>
      <ChatWorkspace key={id || 'draft'} id={id} {...props} />
    </Suspense>
  )
}
function App() {
  const [light, setLight] = useState(
    () => localStorage.getItem('rs-theme') === 'light',
  )
  const [mobile, setMobile] = useState(false)
  const [revision, setRevision] = useState(0)
  const [toast, setToast] = useState('')
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const loc = useLocation()
  const chats = useResource<Chat[]>('/conversations', revision)
  const health = useResource<{ status: string }>('/health', 0, true)
  function notify(s: string) {
    setToast(s)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setToast(''), 5000)
  }
  function changed() {
    setRevision((n) => n + 1)
  }
  function toggle() {
    setLight((v) => !v)
  }
  useEffect(() => {
    document.documentElement.dataset.theme = light ? 'light' : 'dark'
    localStorage.setItem('rs-theme', light ? 'light' : 'dark')
  }, [light])
  useEffect(() => {
    setMobile(false)
    window.scrollTo(0, 0)
  }, [loc.pathname])
  useEffect(() => {
    if (!mobile) return
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobile(false)
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [mobile])
  const page = loc.pathname.startsWith('/chat/')
    ? 'Conversation'
    : navItems.find((x) => x.to === loc.pathname)?.name ||
      (loc.pathname === '/settings' ? 'Settings' : 'Page not found')
  return (
    <div className="app-shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      {mobile && (
        <button
          className="scrim"
          onClick={() => setMobile(false)}
          aria-label="Close navigation"
        />
      )}
      <aside className={'sidebar ' + (mobile ? 'open' : '')}>
        <Link to="/" className="brand">
          <img src="/sphere.svg" alt="" />
          <span>
            ResearchSphere <em>AI</em>
          </span>
        </Link>
        <nav className="nav">
          <div className="side-label">WORKSPACE</div>
          {navItems.map(({ to, name, icon: Icon }) => (
            <NavLink end to={to} key={to}>
              <Icon size={18} />
              {name}
            </NavLink>
          ))}
        </nav>
        <div className="recent-side">
          <div className="side-label">RECENT CHATS</div>
          {chats.data?.length ? (
            chats.data.slice(0, 5).map((c) => (
              <NavLink to={'/chat/' + c.id} key={c.id}>
                <MessageSquare size={14} />
                <span>{c.title}</span>
              </NavLink>
            ))
          ) : (
            <small>
              {chats.error
                ? 'Chat history unavailable'
                : chats.data
                  ? 'No chats yet'
                  : 'Loading…'}
            </small>
          )}
        </div>
        <div className="sidebar-bottom">
          <NavLink className="settings-nav" to="/settings">
            <Settings2 size={17} />
            Settings
          </NavLink>
          <div className="identity">
            <div className="avatar">
              <CircleDot size={19} />
            </div>
            <div>
              <strong>Personal workspace</strong>
              <small>Local environment</small>
            </div>
          </div>
        </div>
      </aside>
      <main id="main">
        <div className="topbar">
          <div className="breadcrumb">
            <button
              className="icon mobile-menu"
              aria-label="Open navigation"
              aria-expanded={mobile}
              onClick={() => setMobile(true)}
            >
              <Menu size={20} />
            </button>
            <PanelLeft className="desktop-only" size={16} />
            <span>Workspace</span>
            <ChevronRight size={12} />
            <strong>{page}</strong>
          </div>
          <div className="top-actions">
            <span className={'online ' + (health.error ? 'offline' : '')}>
              <i />
              {health.error
                ? 'API offline'
                : health.data
                  ? 'System online'
                  : 'Connecting'}
            </span>
            <i className="divider" />
            <button
              className="icon"
              aria-label={'Switch to ' + (light ? 'dark' : 'light') + ' theme'}
              onClick={toggle}
            >
              {light ? <Moon size={17} /> : <Sun size={17} />}
            </button>
          </div>
        </div>
        <div className="content">
          <Routes>
            <Route path="/" element={<Dashboard revision={revision} />} />
            <Route path="/summaries" element={<Intelligence key="summary" />} />
            <Route
              path="/compare"
              element={<Intelligence key="comparison" compare />}
            />
            <Route
              path="/documents"
              element={<Documents {...{ revision, changed, notify }} />}
            />
            <Route
              path="/history"
              element={<History {...{ revision, changed, notify }} />}
            />
            <Route
              path="/chat/:id?"
              element={<ChatRoute {...{ changed, notify }} />}
            />
            <Route
              path="/settings"
              element={<Settings {...{ light, toggle }} />}
            />
            <Route
              path="*"
              element={
                <>
                  <h1>Page not found</h1>
                  <Link to="/">Return to dashboard</Link>
                </>
              }
            />
          </Routes>
        </div>
      </main>
      {toast && (
        <div role="status" className="toast">
          <span>{toast}</span>
          <button
            className="icon"
            aria-label="Dismiss notification"
            onClick={() => setToast('')}
          >
            <X size={14} />
          </button>
        </div>
      )}
    </div>
  )
}
createRoot(document.getElementById('root')!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
)
