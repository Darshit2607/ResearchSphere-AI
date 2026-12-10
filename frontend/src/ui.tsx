import { useEffect, useRef, useState, type ReactNode } from 'react'
import { X, Orbit, AlertCircle, RefreshCw } from 'lucide-react'
import { api, errorText } from './api'

export function useResource<T>(url: string, revision = 0, poll = false) {
  const [result, setResult] = useState<{
    url: string
    data?: T
    error?: string
  }>({ url })
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let live = true
    let timer: ReturnType<typeof setTimeout>
    async function get() {
      try {
        const { data } = await api.get<T>(url)
        if (live) setResult({ url, data })
      } catch (e) {
        if (live) setResult((prev) => ({ ...prev, url, error: errorText(e) }))
      } finally {
        if (live && poll) timer = setTimeout(get, 3500)
      }
    }
    get()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [url, revision, retry, poll])
  return {
    data: result.url === url ? result.data : undefined,
    error: result.url === url ? result.error : undefined,
    reload: () => setRetry((n) => n + 1),
  }
}

export function Modal({
  title,
  close,
  children,
  wide = false,
}: {
  title: string
  close: () => void
  children: ReactNode
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current
    el?.showModal()
    return () => el?.close()
  }, [])
  return (
    <dialog
      ref={ref}
      className={wide ? 'wide' : ''}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="modal-inner">
        <header>
          <h2>{title}</h2>
          <button className="icon" aria-label="Close dialog" onClick={close}>
            <X size={18} />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  )
}
export function Preview({
  id,
  name,
  page = 1,
  close,
}: {
  id: string
  name: string
  page?: number
  close: () => void
}) {
  const url = '/api/documents/' + id + '/preview#page=' + page
  return (
    <Modal title={name} close={close} wide>
      <iframe title={'PDF preview of ' + name} src={url} />
      <a className="text-link" href={url} target="_blank" rel="noreferrer">
        Open PDF in a new tab ↗
      </a>
    </Modal>
  )
}
export function Empty({
  icon: Icon = Orbit,
  title,
  children,
}: {
  icon?: typeof Orbit
  title: string
  children?: ReactNode
}) {
  return (
    <div className="empty">
      <div className="empty-symbol">
        <Icon size={23} strokeWidth={1.4} />
      </div>
      <strong>{title}</strong>
      {children && <p>{children}</p>}
    </div>
  )
}
export function ProblemBox({
  error,
  reload,
}: {
  error: string
  reload: () => void
}) {
  return (
    <div role="alert" className="error-box">
      <AlertCircle size={17} />
      <span>{error}</span>
      <button className="icon" aria-label="Retry" onClick={reload}>
        <RefreshCw size={16} />
      </button>
    </div>
  )
}
export function Skeleton() {
  return <div aria-label="Loading" role="status" className="skeleton" />
}
export function Badge({ status }: { status: string }) {
  return (
    <span className={'badge ' + status.toLowerCase()}>
      <i />
      {status}
    </span>
  )
}
