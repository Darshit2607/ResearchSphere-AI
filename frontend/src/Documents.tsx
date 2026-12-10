import { useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  CloudUpload,
  Eye,
  FileText,
  FolderSearch,
  LoaderCircle,
  Search,
  Trash2,
  TextSearch,
} from 'lucide-react'
import {
  api,
  errorText,
  fileSize,
  formatDate,
  type Config,
  type Doc,
} from './api'
import {
  Badge,
  Empty,
  Modal,
  Preview,
  ProblemBox,
  Skeleton,
  useResource,
} from './ui'

export default function Documents({
  notify,
  changed,
  revision,
}: {
  notify: (s: string) => void
  changed: () => void
  revision: number
}) {
  const docs = useResource<Doc[]>('/documents', revision, true)
  const config = useResource<Config>('/settings')
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [report, setReport] = useState<string[]>([])
  const [deleting, setDeleting] = useState<Doc>()
  const [preview, setPreview] = useState<Doc>()
  const input = useRef<HTMLInputElement>(null)
  async function upload(files: File[]) {
    if (busy || !files.length) return
    setBusy(true)
    setReport([])
    const failures: string[] = []
    let accepted = 0
    for (const f of files) {
      try {
        if (!f.name.toLowerCase().endsWith('.pdf'))
          throw new Error('Choose a PDF file.')
        if (config.data && f.size > config.data.max_upload_mb * 1048576)
          throw new Error('File exceeds the upload limit.')
        const form = new FormData()
        form.append('file', f)
        await api.post('/documents', form)
        accepted++
        docs.reload()
      } catch (e) {
        failures.push(f.name + ' — ' + errorText(e))
      }
    }
    setBusy(false)
    setReport(failures)
    changed()
    if (accepted)
      notify(
        accepted +
          ' ' +
          (accepted === 1 ? 'document' : 'documents') +
          ' queued for indexing.',
      )
    if (!failures.length) setParams({})
    if (input.current) input.current.value = ''
  }
  async function remove() {
    if (!deleting) return
    try {
      await api.delete('/documents/' + deleting.id)
      changed()
      notify('Document deleted.')
      setDeleting(undefined)
    } catch (e) {
      notify(errorText(e))
    }
  }
  const drop = (
    <button
      type="button"
      className={'drop ' + (drag ? 'drag' : '')}
      disabled={busy}
      onClick={() => input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault()
        setDrag(true)
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDrag(false)
        upload(Array.from(e.dataTransfer.files))
      }}
    >
      {busy ? <LoaderCircle className="spin" /> : <CloudUpload size={30} />}
      <strong>
        {busy ? 'Uploading documents…' : 'Drop PDFs here or browse files'}
      </strong>
      <small>
        Multiple files supported
        {config.data ? ' · ' + config.data.max_upload_mb + ' MB per PDF' : ''}
      </small>
    </button>
  )
  const filtered = docs.data?.filter((d) =>
    d.name.toLowerCase().includes(query.toLowerCase()),
  )
  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Documents</h1>
          <p>Manage the source material for your research.</p>
        </div>
      </div>
      <input
        ref={input}
        type="file"
        multiple
        accept=".pdf,application/pdf"
        hidden
        onChange={(e) => upload(Array.from(e.target.files || []))}
      />
      {drop}
      {report.map((s) => (
        <p role="alert" className="error-box" key={s}>
          {s}
        </p>
      ))}
      <section className="panel library">
        <div className="panel-heading">
          <h2>
            <FileText />
            Document library
          </h2>
          <label className="search">
            <Search size={15} />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search documents"
              placeholder="Search documents"
            />
          </label>
        </div>
        {docs.error && <ProblemBox error={docs.error} reload={docs.reload} />}
        {!filtered ? (
          !docs.error && <Skeleton />
        ) : filtered.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {[
                    'Name',
                    'Size',
                    'Pages',
                    'Uploaded',
                    'Status',
                    'Actions',
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filtered.map((d) => (
                  <tr key={d.id}>
                    <td>
                      <button
                        onClick={() => setPreview(d)}
                        className="filename"
                      >
                        <FileText size={17} />
                        {d.name}
                      </button>
                      {d.error && <small className="failure">{d.error}</small>}
                    </td>
                    <td>{fileSize(d.size)}</td>
                    <td>{d.pages || '—'}</td>
                    <td>{formatDate(d.created_at)}</td>
                    <td>
                      <Badge status={d.status} />
                    </td>
                    <td>
                      <div className="actions">
                        {d.status === 'Ready' && (
                          <Link
                            className="icon"
                            aria-label={'Summarize ' + d.name}
                            title="Summarize document"
                            to={'/summaries?document=' + d.id}
                          >
                            <TextSearch size={16} />
                          </Link>
                        )}
                        <button
                          className="icon"
                          aria-label={'Preview ' + d.name}
                          onClick={() => setPreview(d)}
                        >
                          <Eye size={16} />
                        </button>
                        <button
                          className="icon danger"
                          aria-label={'Delete ' + d.name}
                          onClick={() => setDeleting(d)}
                        >
                          <Trash2 size={16} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty
            icon={FolderSearch}
            title={query ? 'No matching documents' : 'No documents yet'}
          >
            {query
              ? 'Try another file name.'
              : 'Upload a text-based PDF to begin indexing.'}
          </Empty>
        )}
      </section>
      {params.has('upload') && (
        <Modal title="Upload PDFs" close={() => setParams({})}>
          {drop}
          {report.map((s) => (
            <p className="error-box" key={s}>
              {s}
            </p>
          ))}
        </Modal>
      )}
      {preview && <Preview {...preview} close={() => setPreview(undefined)} />}
      {deleting && (
        <Modal title="Delete document?" close={() => setDeleting(undefined)}>
          <p>
            Remove {deleting.name} and its indexed chunks from the workspace?
          </p>
          <div className="dialog-actions">
            <button className="btn" onClick={() => setDeleting(undefined)}>
              Cancel
            </button>
            <button className="btn destructive" onClick={remove}>
              Delete document
            </button>
          </div>
        </Modal>
      )}
    </>
  )
}
