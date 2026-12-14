import { useState } from 'react'
import { ExternalLink, FileText } from 'lucide-react'
import { webLink, type Source } from './api'
import { Modal, Preview } from './ui'

export default function SourceDetails({
  source,
  close,
}: {
  source: Source
  close: () => void
}) {
  const [preview, setPreview] = useState(false)
  const link = webLink(source)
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
      <p className="muted">{source.page === null ? link?.hostname : 'Page ' + source.page}</p>
      <blockquote>{source.excerpt}</blockquote>
      {link ? (
        <a className="btn" href={link.href} target="_blank" rel="noopener noreferrer">
          <ExternalLink size={15} />
          Open web source
        </a>
      ) : source.document_id ? (
        <button className="btn" onClick={() => setPreview(true)}>
          <FileText size={15} />
          Open source page
        </button>
      ) : (
        <small>{source.page === null ? 'Web link unavailable' : 'Original document removed'}</small>
      )}
    </Modal>
  )
}
