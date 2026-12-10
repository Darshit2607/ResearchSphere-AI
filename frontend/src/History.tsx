import { useState } from 'react'
import { Link } from 'react-router-dom'
import { MessageSquare, Pencil, Plus, Search, Trash2 } from 'lucide-react'
import { api, type Chat, errorText, formatDate } from './api'
import { Empty, Modal, ProblemBox, Skeleton, useResource } from './ui'

export default function History({
  revision,
  changed,
  notify,
}: {
  revision: number
  changed: () => void
  notify: (s: string) => void
}) {
  const chats = useResource<Chat[]>('/conversations', revision)
  const [query, setQuery] = useState('')
  const [action, setAction] = useState<{
    chat: Chat
    kind: 'rename' | 'delete'
  }>()
  const [title, setTitle] = useState('')
  async function save() {
    if (!action) return
    try {
      if (action.kind === 'rename')
        await api.patch('/conversations/' + action.chat.id, {
          title: title.trim(),
        })
      else await api.delete('/conversations/' + action.chat.id)
      notify(
        action.kind === 'rename'
          ? 'Conversation renamed.'
          : 'Conversation deleted.',
      )
      setAction(undefined)
      changed()
    } catch (e) {
      notify(errorText(e))
    }
  }
  const filtered = chats.data?.filter((c) =>
    c.title.toLowerCase().includes(query.toLowerCase()),
  )
  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Conversation history</h1>
          <p>Return to previous questions and their sources.</p>
        </div>
        <Link to="/chat" className="btn primary">
          <Plus size={16} />
          New chat
        </Link>
      </div>
      <section className="panel">
        <div className="panel-heading">
          <h2>Conversations</h2>
          <label className="search">
            <Search size={15} />
            <input
              aria-label="Search conversations"
              placeholder="Search conversations"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
        </div>
        {chats.error && (
          <ProblemBox error={chats.error} reload={chats.reload} />
        )}
        {!filtered ? (
          !chats.error && <Skeleton />
        ) : filtered.length ? (
          filtered.map((c) => (
            <div className="record" key={c.id}>
              <MessageSquare />
              <Link className="grow" to={'/chat/' + c.id}>
                <strong>{c.title}</strong>
                <small>{formatDate(c.updated_at)}</small>
              </Link>
              <button
                className="icon"
                aria-label={'Rename ' + c.title}
                onClick={() => {
                  setAction({ chat: c, kind: 'rename' })
                  setTitle(c.title)
                }}
              >
                <Pencil size={15} />
              </button>
              <button
                className="icon danger"
                aria-label={'Delete ' + c.title}
                onClick={() => setAction({ chat: c, kind: 'delete' })}
              >
                <Trash2 size={15} />
              </button>
            </div>
          ))
        ) : (
          <Empty
            title={query ? 'No matching conversations' : 'No conversations yet'}
            icon={MessageSquare}
          >
            {query ? (
              'Try another search.'
            ) : (
              <Link to="/chat">Start your first conversation</Link>
            )}
          </Empty>
        )}
      </section>
      {action && (
        <Modal
          title={
            action.kind === 'rename'
              ? 'Rename conversation'
              : 'Delete conversation?'
          }
          close={() => setAction(undefined)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault()
              save()
            }}
          >
            {action.kind === 'rename' ? (
              <input
                autoFocus
                className="field"
                aria-label="Conversation title"
                maxLength={160}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            ) : (
              <p>Delete “{action.chat.title}” and its messages?</p>
            )}
            <div className="dialog-actions">
              <button
                type="button"
                className="btn"
                onClick={() => setAction(undefined)}
              >
                Cancel
              </button>
              <button
                className={
                  'btn ' +
                  (action.kind === 'rename' ? 'primary' : 'destructive')
                }
                disabled={action.kind === 'rename' && !title.trim()}
              >
                {action.kind === 'rename'
                  ? 'Save title'
                  : 'Delete conversation'}
              </button>
            </div>
          </form>
        </Modal>
      )}
    </>
  )
}
