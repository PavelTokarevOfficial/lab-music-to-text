import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { api, errorMessage } from './api'
import type { AlgorithmInfo, TrackDetail, TrackSummary, UploadError, VocalProgress, VocalStatus } from './api'

const STATUS_TEXT: Record<VocalStatus, string> = {
  queued: 'В очереди',
  processing: 'Обрабатываем…',
  ready: 'Готово',
  error: 'Ошибка',
}

function isActive(status: VocalStatus): boolean {
  return status === 'queued' || status === 'processing'
}

function formatClock(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return '0:00'
  const whole = Math.floor(totalSeconds)
  const minutes = Math.floor(whole / 60)
  const seconds = whole % 60
  return `${minutes}:${String(seconds).padStart(2, '0')}`
}

function formatRounding(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—'
  if (seconds < 60) return `${seconds.toFixed(2).replace('.', ',')} с`
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round(seconds % 60)
  return `${minutes} мин ${rest} с`
}

function formatSize(bytes: number | null | undefined): string {
  if (!bytes) return '—'
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} КБ`
  return `${(bytes / (1024 * 1024)).toFixed(1).replace('.', ',')} МБ`
}

function formatChannels(channels: number | null | undefined): string {
  if (!channels) return '—'
  if (channels === 1) return 'моно'
  if (channels === 2) return 'стерео'
  return `${channels} кан.`
}

function formatDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })
}

function StatusBadge({
  status,
  elapsed,
  progress,
}: {
  status: VocalStatus
  elapsed?: number | null
  progress?: VocalProgress | null
}) {
  const label =
    status === 'ready' && elapsed
      ? `Готово · ${formatRounding(elapsed)}`
      : status === 'processing' && progress
        ? `${STATUS_TEXT[status]} ${progress.percent}%`
        : STATUS_TEXT[status]
  return (
    <span className={`badge badge--${status}`}>
      {isActive(status) && <span className="spinner" aria-hidden="true" />}
      {label}
    </span>
  )
}

export default function App() {
  const [tracks, setTracks] = useState<TrackSummary[]>([])
  const [algorithm, setAlgorithm] = useState<AlgorithmInfo | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<TrackDetail | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadErrors, setUploadErrors] = useState<UploadError[]>([])
  const [actionError, setActionError] = useState<string | null>(null)
  const [retrying, setRetrying] = useState(false)
  const [loading, setLoading] = useState(true)
  const inputRef = useRef<HTMLInputElement>(null)
  const selectedRef = useRef(selectedId)
  selectedRef.current = selectedId

  const refreshList = useCallback(async () => {
    const payload = await api.listTracks()
    setTracks(payload.tracks)
    setAlgorithm(payload.algorithm)
    return payload.tracks
  }, [])

  const refreshDetail = useCallback(async (id: string, initial = false) => {
    const next = await api.getTrack(id)
    if (selectedRef.current !== id) return
    setDetail((previous) => (initial || !previous || previous.id !== id ? next : next))
  }, [])

  // Initial load + pick the newest track when nothing is selected.
  useEffect(() => {
    let cancelled = false
    refreshList()
      .then((list) => {
        if (cancelled) return
        if (!selectedRef.current && list.length > 0) setSelectedId(list[0].id)
      })
      .catch((error) => {
        if (!cancelled) setActionError(errorMessage(error))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [refreshList])

  // Load details when the selected track changes.
  useEffect(() => {
    if (!selectedId) {
      setDetail(null)
      return
    }
    let cancelled = false
    setDetail(null)
    api
      .getTrack(selectedId)
      .then((next) => {
        if (!cancelled) setDetail(next)
      })
      .catch((error) => {
        if (!cancelled) setActionError(errorMessage(error))
      })
    return () => {
      cancelled = true
    }
  }, [selectedId])

  const hasActive = tracks.some((track) => isActive(track.vocal.status)) || Boolean(detail && isActive(detail.vocal.status))

  // Simple polling while something is queued or processing.
  useEffect(() => {
    if (!hasActive) return
    const timer = window.setInterval(() => {
      refreshList().catch(() => undefined)
      const id = selectedRef.current
      if (id) refreshDetail(id).catch(() => undefined)
    }, 700)
    return () => window.clearInterval(timer)
  }, [hasActive, refreshDetail, refreshList])

  const handleFiles = async (files: File[]) => {
    if (files.length === 0 || uploading) return
    setUploading(true)
    setUploadErrors([])
    setActionError(null)
    try {
      const result = await api.upload(files)
      setUploadErrors(result.errors)
      await refreshList()
      if (result.tracks.length > 0) {
        const first = result.tracks[0]
        setDetail(first)
        setSelectedId(first.id)
      }
    } catch (error) {
      setUploadErrors([{ filename: 'Загрузка', error: errorMessage(error) }])
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  const onInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    void handleFiles(Array.from(event.target.files ?? []))
  }

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    void handleFiles(Array.from(event.dataTransfer.files ?? []))
  }

  const handleDelete = async (id: string) => {
    setActionError(null)
    try {
      await api.remove(id)
      const list = await refreshList()
      if (selectedRef.current === id) {
        setDetail(null)
        setSelectedId(list[0]?.id ?? null)
      }
    } catch (error) {
      setActionError(errorMessage(error))
    }
  }

  const handleRetry = async () => {
    if (!detail || retrying) return
    setRetrying(true)
    setActionError(null)
    try {
      const next = await api.retry(detail.id)
      setDetail(next)
      await refreshList()
    } catch (error) {
      setActionError(errorMessage(error))
    } finally {
      setRetrying(false)
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <h1>Vocal Lab</h1>
        <p>
          Выделение вокала лёгкой нейросетью MDX-Net Voc_FT (64 МБ) через ONNX Runtime, только CPU,
          без PyTorch. 20 секунд трека — около 40 секунд, 4 минуты — около 7 минут.
        </p>
      </header>

      <section className="card upload" aria-label="Загрузка треков">
        <label
          className={`dropzone${uploading ? ' is-busy' : ''}`}
          onDragOver={(event) => event.preventDefault()}
          onDrop={onDrop}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".mp3,.wav,.flac,.m4a,.aac,.ogg,.oga,.opus,.aiff,.aif,.wma,audio/*"
            onChange={onInputChange}
            disabled={uploading}
          />
          <strong>{uploading ? 'Загружаем…' : 'Выбрать файлы или перетащить сюда'}</strong>
          <span>Можно несколько файлов сразу · MP3, WAV, FLAC, M4A, OGG, OPUS · до 200 МБ каждый</span>
        </label>
        {uploadErrors.length > 0 && (
          <ul className="errors" role="alert">
            {uploadErrors.map((item, index) => (
              <li key={`${item.filename}-${index}`}>
                <b>{item.filename}:</b> {item.error}
              </li>
            ))}
          </ul>
        )}
        {actionError && (
          <p className="errors errors--single" role="alert">
            {actionError}
          </p>
        )}
      </section>

      {detail && (
        <section className="card workspace" key={detail.id}>
          <div className="workspace-head">
            <div>
              <h2>{detail.title}</h2>
              <p className="meta">
                {detail.artist ? `${detail.artist} · ` : ''}
                {formatClock(detail.duration_sec)} · {formatSize(detail.size_bytes)}
                {algorithm ? ` · ${algorithm.name}` : ''}
              </p>
            </div>
            <div className="workspace-actions">
              <StatusBadge
                status={detail.vocal.status}
                elapsed={detail.vocal.elapsed_sec}
                progress={detail.vocal.progress}
              />
              <button
                type="button"
                className="btn btn--danger"
                onClick={() => void handleDelete(detail.id)}
                title="Удалить трек"
              >
                Удалить
              </button>
            </div>
          </div>

          <div className="columns">
            <article className="column">
              <h3>Оригинал</h3>
              <p className="column-note">Исходный микс</p>
              <audio controls preload="metadata" src={detail.original.audio_url} />
              <dl className="specs">
                <div>
                  <dt>Формат</dt>
                  <dd>{(detail.format_name ?? '—').toUpperCase()}</dd>
                </div>
                <div>
                  <dt>Частота</dt>
                  <dd>{detail.format.sample_rate ? `${(detail.format.sample_rate / 1000).toFixed(1).replace('.0', '')} кГц` : '—'}</dd>
                </div>
                <div>
                  <dt>Каналы</dt>
                  <dd>{formatChannels(detail.format.channels)}</dd>
                </div>
                <div>
                  <dt>Размер</dt>
                  <dd>{formatSize(detail.size_bytes)}</dd>
                </div>
              </dl>
              <a className="link" href={detail.original.download_url}>
                Скачать оригинал
              </a>
            </article>

            <article className="column">
              <h3>Вокал</h3>
              <p className="column-note">Только голос · MP3 44,1 кГц · 192 кбит/с</p>
              {detail.vocal.status === 'ready' && detail.vocal.audio_url ? (
                <>
                  <audio controls preload="metadata" src={detail.vocal.audio_url} />
                  <dl className="specs">
                    <div>
                      <dt>Обработка</dt>
                      <dd>{formatRounding(detail.vocal.elapsed_sec)}</dd>
                    </div>
                    <div>
                      <dt>Размер</dt>
                      <dd>{formatSize(detail.vocal.size_bytes)}</dd>
                    </div>
                  </dl>
                  <a className="link" href={detail.vocal.download_url ?? undefined}>
                    Скачать вокал
                  </a>
                </>
              ) : detail.vocal.status === 'error' ? (
                <div className="vocal-state vocal-state--error">
                  <p>Не удалось выделить вокал.</p>
                  <pre>{detail.vocal.error ?? 'Неизвестная ошибка'}</pre>
                  <button type="button" className="btn" onClick={() => void handleRetry()} disabled={retrying}>
                    {retrying ? 'Запускаем…' : 'Повторить'}
                  </button>
                </div>
              ) : (
                <div className={`vocal-state${detail.vocal.status === 'processing' ? ' vocal-state--progress' : ''}`}>
                  <span className="spinner" aria-hidden="true" />
                  <p>
                    {detail.vocal.status === 'processing'
                      ? (detail.vocal.progress?.message ?? 'Выделяем вокал…')
                      : 'В очереди…'}
                  </p>
                  {detail.vocal.status === 'processing' && detail.vocal.progress && (
                    <>
                      <div
                        className="progress"
                        role="progressbar"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={detail.vocal.progress.percent}
                      >
                        <span style={{ width: `${detail.vocal.progress.percent}%` }} />
                      </div>
                      <small className="meta">{detail.vocal.progress.percent}%</small>
                    </>
                  )}
                </div>
              )}
            </article>

            <article className="column column--placeholder">
              <h3>Текст и тайминги</h3>
              <p className="column-note">Шаг 2</p>
              <div className="placeholder">
                <p>Здесь появятся субтитры.</p>
                <small>Появятся после подключения распознавания речи (шаг 2).</small>
              </div>
            </article>
          </div>
        </section>
      )}

      <section className="card tracks" aria-label="Загруженные треки">
        <div className="tracks-head">
          <h2>Загруженные треки {tracks.length > 0 && <span className="count">{tracks.length}</span>}</h2>
          <button type="button" className="btn btn--ghost" onClick={() => void refreshList().catch(() => undefined)}>
            Обновить
          </button>
        </div>
        {loading ? (
          <p className="empty">Загружаем список…</p>
        ) : tracks.length === 0 ? (
          <p className="empty">Пока ничего не загружено. Выберите один или несколько аудиофайлов выше.</p>
        ) : (
          <ul className="track-list">
            {tracks.map((track) => (
              <li key={track.id} className={track.id === selectedId ? 'is-selected' : ''}>
                <button type="button" className="track-main" onClick={() => setSelectedId(track.id)}>
                  <span className="track-info">
                    <strong>{track.title}</strong>
                    <span className="meta">
                      {track.artist ? `${track.artist} · ` : ''}
                      {formatClock(track.duration_sec)} · {formatSize(track.size_bytes)}
                      {track.created_at ? ` · ${formatDate(track.created_at)}` : ''}
                      {track.vocal.status === 'processing' && track.vocal.progress
                        ? ` · ${track.vocal.progress.message}`
                        : ''}
                    </span>
                  </span>
                  <StatusBadge
                    status={track.vocal.status}
                    elapsed={track.vocal.elapsed_sec}
                    progress={track.vocal.progress}
                  />
                </button>
                <button
                  type="button"
                  className="btn btn--danger btn--small"
                  onClick={() => void handleDelete(track.id)}
                  title="Удалить трек"
                >
                  Удалить
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
