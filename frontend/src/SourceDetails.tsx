import { useState } from 'react'
import { FileText } from 'lucide-react'
import type { Source } from './api'
import { Modal, Preview } from './ui'

export default function SourceDetails({
  source,
  close,
}: {
  source: Source
  close: () => void
}) {
  const [preview, setPreview] = useState(false)
  if (preview && source.document_id)
    return (
      <Preview
        id={source.document_id}
        name={source.name}
        page={source.page}
        close={() => setPreview(false)}
      />
    )
  return (
    <Modal title={'Source [' + source.ref + ']'} close={close}>
      <h3>{source.name}</h3>
      <p className="muted">Page {source.page}</p>
      <blockquote>{source.excerpt}</blockquote>
      {source.document_id ? (
        <button className="btn" onClick={() => setPreview(true)}>
          <FileText size={15} />
          Open source page
        </button>
      ) : (
        <small>Original document removed</small>
      )}
    </Modal>
  )
}
