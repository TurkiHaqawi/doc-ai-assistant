import { useEffect, useRef } from 'react'

/** Call `fn` now and then every `ms` while `enabled`; stops on unmount. */
export function usePolling(fn: () => void | Promise<void>, ms: number, enabled = true) {
  const fnRef = useRef(fn)
  useEffect(() => {
    fnRef.current = fn
  })
  useEffect(() => {
    if (!enabled) return
    void fnRef.current()
    const id = setInterval(() => void fnRef.current(), ms)
    return () => clearInterval(id)
  }, [ms, enabled])
}
