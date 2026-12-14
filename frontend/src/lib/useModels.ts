import { useState } from 'react'
import { api, type ModelsStatus } from './api'
import { usePolling } from './usePolling'

/** Which answer models are usable right now; refreshed every 30 s. null = unknown. */
export function useModels(): ModelsStatus | null {
  const [m, setM] = useState<ModelsStatus | null>(null)
  usePolling(async () => {
    try {
      setM(await api.models())
    } catch {
      setM(null)
    }
  }, 30000)
  return m
}
