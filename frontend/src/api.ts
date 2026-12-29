export type VocalStatus = 'queued' | 'processing' | 'ready' | 'error'

export interface VocalProgress {
  stage: string
  percent: number
  message: string
}

export interface VocalSummary {
  status: VocalStatus
  elapsed_sec: number | null
  error: string | null
  progress: VocalProgress | null
}

export interface TrackSummary {
  id: string
  title: string
  original_filename: string
  created_at: string
  duration_sec: number
  size_bytes: number
  artist: string | null
  format_name: string | null
  vocal: VocalSummary
}

export interface VocalDetail extends VocalSummary {
  started_at: string | null
  finished_at: string | null
  size_bytes: number | null
  audio_url: string | null
  download_url: string | null
}

export interface TrackDetail {
  id: string
  title: string
  original_filename: string
  created_at: string
  duration_sec: number
  size_bytes: number
  artist: string | null
  format_name: string | null
  format: {
    codec: string | null
    sample_rate: number | null
    channels: number | null
    bitrate: number | null
    format_name: string | null
    artist: string | null
    album: string | null
  }
  original: {
    audio_url: string
    download_url: string
    mime: string
    size_bytes: number
    filename: string
  }
  vocal: VocalDetail
}

export interface AlgorithmInfo {
  id: string
  name: string
  summary: string
}

export interface TracksResponse {
  tracks: TrackSummary[]
  algorithm: AlgorithmInfo
}

export interface UploadError {
  filename: string
  error: string
}

export interface UploadResponse {
  tracks: TrackDetail[]
  errors: UploadError[]
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    let message = `Ошибка ${response.status}`
    try {
      const payload = await response.json()
      if (typeof payload?.detail === 'string') message = payload.detail
    } catch {
      // Non-JSON error body; keep the generic message.
    }
    throw new Error(message)
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export const api = {
  listTracks: () => request<TracksResponse>('/api/tracks'),
  getTrack: (id: string) => request<TrackDetail>(`/api/tracks/${id}`),
  upload: (files: File[]) => {
    const form = new FormData()
    for (const file of files) form.append('files', file)
    return request<UploadResponse>('/api/tracks', { method: 'POST', body: form })
  },
  remove: (id: string) => request<void>(`/api/tracks/${id}`, { method: 'DELETE' }),
  retry: (id: string) => request<TrackDetail>(`/api/tracks/${id}/retry`, { method: 'POST' }),
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
