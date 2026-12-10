import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  BookOpen,
  FileText,
  Files,
  GitCompareArrows,
  LoaderCircle,
  TextSearch,
} from 'lucide-react'
import { api, errorText, type Doc, type Source } from './api'
import { Empty, ProblemBox, Skeleton, useResource } from './ui'
import SourceDetails from './SourceDetails'

const modes = {
  short: 'Short summary',
  detailed: 'Detailed summary',
  key_findings: 'Key findings',
  concepts: 'Important concepts',
  conclusions: 'Main conclusions',
}
const comparisonSections = {
  common_concepts: 'Common findings',
  major_differences: 'Major differences',
  contradictory_findings: 'Contradictory findings',
  unique_contributions: 'Unique contributions',
  overall_conclusions: 'Overall conclusions',
}
type Mode = keyof typeof modes
type Point = { text: string; refs: number[] }
type Overview = { document_id: string; name: string; points: Point[] }
type Summary = Overview & { mode: Mode; citations: Source[] }
type Comparison = Record<keyof typeof comparisonSections, Point[]> & {
  overviews: Overview[]
  rows: { parameter: string; cells: Record<string, Point[]> }[]
  citations: Source[]
}
type Report = { title: string; points: Point[] }[]

function CitedPoint({
  point,
  inspect,
}: {
  point: Point
  inspect: (ref: number) => void
}) {
  return (
    <>
      {point.text}
      {point.refs.map((ref) => (
        <button
          key={ref}
          type="button"
          className="cite"
          aria-label={'Inspect source ' + ref}
          onClick={() => inspect(ref)}
        >
          [{ref}]
        </button>
      ))}
    </>
  )
}

function ComparisonTable({
  report,
  inspect,
}: {
  report: Comparison
  inspect: (ref: number) => void
}) {
  return (
    <section className="panel comparison-panel">
      <div className="panel-heading">
        <h2 id="comparison-title">
          <GitCompareArrows />
          Side-by-side comparison
        </h2>
      </div>
      {report.rows.length ? (
        <div
          className="comparison-scroll"
          role="region"
          aria-labelledby="comparison-title"
          tabIndex={0}
        >
          <table
            className="comparison-table"
            aria-labelledby="comparison-title"
          >
            <thead>
              <tr>
                <th scope="col">Parameter</th>
                {report.overviews.map((doc) => (
                  <th scope="col" key={doc.document_id}>
                    <span className="comparison-doc">
                      <FileText size={15} />
                      {doc.name}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {report.rows.map((row) => (
                <tr key={row.parameter}>
                  <th scope="row">{row.parameter}</th>
                  {report.overviews.map((doc) => {
                    const facts = row.cells[doc.document_id]
                    return (
                      <td key={doc.document_id}>
                        {facts.length ? (
                          facts.map((point, i) => (
                            <p key={i}>
                              <CitedPoint point={point} inspect={inspect} />
                            </p>
                          ))
                        ) : (
                          <span className="not-reported">Not reported</span>
                        )}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="analysis-status">
          No supported comparison parameters were found in these documents.
        </p>
      )}
    </section>
  )
}

export default function Intelligence({
  compare = false,
}: {
  compare?: boolean
}) {
  const [params] = useSearchParams()
  const docs = useResource<Doc[]>('/documents', 0, true)
  const [ids, setIds] = useState<string[]>(() =>
    params.get('document') ? [params.get('document')!] : [],
  )
  const [mode, setMode] = useState<Mode>('short')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [sections, setSections] = useState<Report>()
  const [comparison, setComparison] = useState<Comparison>()
  const [sources, setSources] = useState<Source[]>([])
  const [source, setSource] = useState<Source>()
  const current = useRef<AbortController | null>(null)
  useEffect(() => () => current.current?.abort(), [])
  const ready = docs.data?.filter((d) => d.status === 'Ready') || []
  const selected = ready.filter((d) => ids.includes(d.id))
  const required = compare ? 2 : 1
  const title = compare ? 'Document comparison' : 'Document summaries'

  function clearResult() {
    setSections(undefined)
    setComparison(undefined)
    setSources([])
    setError('')
  }
  function inspect(ref: number) {
    setSource(sources.find((s) => s.ref === ref))
  }
  function choose(next: string[]) {
    setIds(next)
    clearResult()
  }
  async function run() {
    if (current.current || selected.length < required) return
    const controller = new AbortController()
    current.current = controller
    setBusy(true)
    clearResult()
    try {
      if (compare) {
        const { data } = await api.post<Comparison>(
          '/comparisons',
          { document_ids: selected.map((d) => d.id) },
          { signal: controller.signal },
        )
        const comparisons = (
          Object.keys(comparisonSections) as (keyof typeof comparisonSections)[]
        ).map((key) => ({ title: comparisonSections[key], points: data[key] }))
        setComparison(data)
        setSections(comparisons)
        setSources(data.citations)
      } else {
        const { data } = await api.post<Summary>(
          '/documents/' + selected[0].id + '/summary',
          { mode },
          { signal: controller.signal },
        )
        setSections([
          { title: modes[data.mode] + ' · ' + data.name, points: data.points },
        ])
        setSources(data.citations)
      }
    } catch (e) {
      if (!controller.signal.aborted) setError(errorText(e))
    } finally {
      current.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return (
    <>
      <div className="page-heading">
        <div>
          <h1>{title}</h1>
          <p>
            {compare
              ? 'Compare findings across your source documents.'
              : 'Read a focused, cited account of a document.'}
          </p>
        </div>
      </div>
      {docs.error && <ProblemBox error={docs.error} reload={docs.reload} />}
      {!docs.data ? (
        !docs.error && <Skeleton />
      ) : ready.length < required ? (
        <section className="panel">
          <Empty
            icon={Files}
            title={
              compare ? 'Two ready documents needed' : 'Add a ready document'
            }
          >
            <Link to="/documents">Open the document library</Link> to upload
            PDFs or check indexing.
          </Empty>
        </section>
      ) : (
        <section className="panel intelligence-form">
          <div className="panel-heading">
            <h2>
              {compare ? <GitCompareArrows /> : <TextSearch />}Source selection
            </h2>
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              run()
            }}
          >
            <fieldset disabled={busy}>
              {compare ? (
                <>
                  <legend>Select 2–8 documents</legend>
                  <div className="document-choices">
                    {ready.map((d) => (
                      <label className="choice" key={d.id}>
                        <input
                          type="checkbox"
                          checked={ids.includes(d.id)}
                          disabled={!ids.includes(d.id) && selected.length >= 8}
                          onChange={(e) =>
                            choose(
                              e.target.checked
                                ? [...ids, d.id]
                                : ids.filter((id) => id !== d.id),
                            )
                          }
                        />
                        {d.name}
                      </label>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  <label>
                    Document
                    <select
                      className="field"
                      value={selected[0]?.id || ''}
                      onChange={(e) => choose([e.target.value])}
                    >
                      <option value="">Choose a document</option>
                      {ready.map((d) => (
                        <option key={d.id} value={d.id}>
                          {d.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Summary format
                    <select
                      className="field"
                      value={mode}
                      onChange={(e) => {
                        setMode(e.target.value as Mode)
                        clearResult()
                      }}
                    >
                      {Object.entries(modes).map(([key, label]) => (
                        <option key={key} value={key}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                </>
              )}
            </fieldset>
            <button
              className="btn primary"
              disabled={busy || selected.length < required}
            >
              {busy ? (
                <LoaderCircle size={16} className="spin" />
              ) : (
                <BookOpen size={16} />
              )}
              {busy
                ? 'Analyzing sources…'
                : compare
                  ? 'Compare documents'
                  : 'Generate summary'}
            </button>
          </form>
        </section>
      )}
      {busy && (
        <div role="status" className="analysis-status">
          Reading indexed passages and checking citations. Longer documents can
          take several model calls.
        </div>
      )}
      {error && <ProblemBox error={error} reload={run} />}
      {comparison && <ComparisonTable report={comparison} inspect={inspect} />}
      {sections && (
        <div className="report-sections">
          {sections.map((section, index) => (
            <section className="panel" key={index}>
              <div className="panel-heading">
                <h2>{section.title}</h2>
              </div>
              {section.points.length ? (
                <ul className="findings">
                  {section.points.map((p, i) => (
                    <li key={i}>
                      <CitedPoint point={p} inspect={inspect} />
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="analysis-status">
                  Insufficient evidence for this section.
                </p>
              )}
            </section>
          ))}
        </div>
      )}
      {source && (
        <SourceDetails source={source} close={() => setSource(undefined)} />
      )}
    </>
  )
}
