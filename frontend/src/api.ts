import axios from 'axios'

export type Doc = {
  id: string
  name: string
  size: number
  pages: number
  chunks: number
  status: 'Pending' | 'Processing' | 'Ready' | 'Failed'
  error: string | null
  created_at: string
}
export type Chat = { id: string; title: string; updated_at: string }
export type Source = {
  ref: number
  name: string
  excerpt: string
} & (
  | { document_id: string | null; page: number; url?: never }
  | { document_id: null; page: null; url: string }
)

export function webLink(source: Source) {
  if (!source.url) return
  try {
    const url = new URL(source.url)
    if (['https:', 'http:'].includes(url.protocol) && !url.username && !url.password)
      return url
  } catch {
    return undefined
  }
}
export type Message = {
  id: number
  role: 'assistant' | 'user'
  content: string
  citations: Source[]
  created_at: string
}
export type DashboardData = {
  documents: number
  chunks: number
  conversations: number
  questions: number
  statuses: Record<Doc['status'], number>
  recent_documents: Doc[]
  recent_conversations: Chat[]
}
export type Config = {
  model: string
  embedding: string
  chunk_size: number
  overlap: number
  top_k: number
  max_distance: number
  context_chars: number
  mmr_lambda: number
  max_upload_mb: number
  groq_configured: boolean
}
export const api = axios.create({ baseURL: '/api' })
export function errorText(e: unknown) {
  if (axios.isAxiosError(e))
    return String(
      e.response?.data?.error ||
        'Could not reach the local API. Check that the backend is running.',
    )
  return e instanceof Error ? e.message : 'Something went wrong.'
}
export const formatDate = (s: string) =>
  new Date(s + (s.endsWith('Z') ? '' : 'Z')).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  })
export const fileSize = (n: number) =>
  n >= 1048576
    ? (n / 1048576).toFixed(1) + ' MB'
    : Math.max(1, Math.round(n / 1024)) + ' KB'

export async function streamAnswer(
  id: string,
  question: string,
  document_ids: string[] | null,
  signal: AbortSignal,
  progress: (text: string) => void,
  turnId: string,
  replaces: string | null,
) {
  const params = new URLSearchParams({ turn_id: turnId })
  if (replaces) params.set('replaces', replaces)
  const response = await fetch('/api/conversations/' + id + '/stream?' + params, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_ids }),
    signal,
  })
  if (!response.ok)
    throw new Error(
      (await response.json()).error || 'Unable to start the response.',
    )
  if (!response.body)
    throw new Error('This browser cannot read streaming responses.')
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let answer: Message | undefined
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += value
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''
      for (const line of lines.filter(Boolean)) {
        const event = JSON.parse(line)
        if (event.type === 'error') throw new Error(event.text)
        if (event.type === 'status') progress(event.text)
        if (event.type === 'answer') answer = event.message
      }
    }
  } finally {
    reader.releaseLock()
  }
  if (!answer)
    throw new Error(
      'Response interrupted. Check the conversation and try again.',
    )
  return answer
}
