import { useCallback, useEffect, useRef, useState } from 'react'
import './MobileCamera.css'

const API = `${window.location.protocol}//${window.location.hostname}:8000`
const WS_PROTOCOL = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
const DETECTION_WS = `${WS_PROTOCOL}//${window.location.hostname}:8000/ws/detections`

// Upload at up to 10 FPS; sendingRef prevents requests from piling up on slower networks.
const FRAME_UPLOAD_INTERVAL_MS = 100

function MobileCamera() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const intervalRef = useRef(null)
  const sendingRef = useRef(false)
  const lastAnnouncementRef = useRef('')
  const lastSpokenAtRef = useRef(0)
  const lastObstacleKeyRef = useRef('')

  const [cameraActive, setCameraActive] = useState(false)
  const [status, setStatus] = useState('STOPPED')
  const [error, setError] = useState('')
  const [voiceEnabled, setVoiceEnabled] = useState(false)
  const [latestAnnouncement, setLatestAnnouncement] = useState('Voice alerts are off')

  const speak = useCallback((message, obstacleKey, distance) => {
    if (!voiceEnabled || !('speechSynthesis' in window)) return

    const now = Date.now()
    if (obstacleKey === lastObstacleKeyRef.current) return

    // CLOSE warnings bypass the cooldown so an urgent obstacle can interrupt a MEDIUM alert.
    if (distance !== 'CLOSE' && now - lastSpokenAtRef.current < 2500) return

    lastObstacleKeyRef.current = obstacleKey
    lastAnnouncementRef.current = message
    lastSpokenAtRef.current = now
    setLatestAnnouncement(message)

    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(message)
    utterance.lang = 'en-IN'
    utterance.rate = 1
    utterance.pitch = 1
    window.speechSynthesis.speak(utterance)
  }, [voiceEnabled])

  useEffect(() => {
    if (!cameraActive) return undefined

    let socket
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      if (cancelled) return
      socket = new WebSocket(DETECTION_WS)

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data)
          const detections = Array.isArray(payload.detections) ? payload.detections : []
          if (!detections.length) {
            lastAnnouncementRef.current = ''
            lastObstacleKeyRef.current = ''
            return
          }

          // Prefer the most urgent obstacle; FAR detections remain visual-only.
          const obstacle = detections.find(item => String(item.distance_level || '').toUpperCase() === 'CLOSE')
            || detections.find(item => String(item.distance_level || '').toUpperCase() === 'MEDIUM')
          if (!obstacle) return

          const objectName = String(obstacle.object || 'obstacle').replaceAll('_', ' ')
          const rawDirection = String(obstacle.direction || '').toUpperCase()
          const direction = ['LEFT'].includes(rawDirection)
            ? 'on your left'
            : ['RIGHT'].includes(rawDirection)
              ? 'on your right'
              : ['CENTER', 'CENTRE', 'MIDDLE'].includes(rawDirection)
                ? 'ahead of you'
                : 'nearby'
          const distance = String(obstacle.distance_level || '').toUpperCase()
          const obstacleKey = `${objectName.toLowerCase()}|${rawDirection}|${distance}`
          const distanceText = distance === 'CLOSE' ? 'Warning! Very close obstacle ' : 'Obstacle '
          speak(`${distanceText}${direction}: ${objectName}.`, obstacleKey, distance)
        } catch (err) {
          console.warn('Voice alert detection message error:', err)
        }
      }

      socket.onclose = () => {
        if (!cancelled) reconnectTimer = setTimeout(connect, 2000)
      }
      socket.onerror = () => socket.close()
    }

    connect()
    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)
      if (socket && socket.readyState <= WebSocket.OPEN) socket.close()
    }
  }, [cameraActive, speak])

  const stopCamera = async () => {
    clearInterval(intervalRef.current)
    intervalRef.current = null

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) videoRef.current.srcObject = null

    setCameraActive(false)
    setStatus('STOPPED')
    if ('speechSynthesis' in window) window.speechSynthesis.cancel()

    try {
      await fetch(`${API}/api/mobile-camera/stop`, { method: 'POST' })
    } catch {
      console.warn('Could not notify backend that camera stopped.')
    }
  }

  const sendFrame = async () => {
    if (!videoRef.current || !canvasRef.current || sendingRef.current || videoRef.current.readyState < 2) return
    sendingRef.current = true

    try {
      const video = videoRef.current
      const canvas = canvasRef.current
      const context = canvas.getContext('2d')
      const uploadScale = Math.min(1, 640 / video.videoWidth)
      canvas.width = Math.max(1, Math.round(video.videoWidth * uploadScale))
      canvas.height = Math.max(1, Math.round(video.videoHeight * uploadScale))
      context.drawImage(video, 0, 0, canvas.width, canvas.height)

      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.65))
      if (!blob) return

      const response = await fetch(`${API}/api/mobile-camera/frame`, {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob,
      })
      if (!response.ok) throw new Error(`Frame upload failed: ${response.status}`)
      setStatus('RUNNING')
    } catch (err) {
      console.error('Frame transmission error:', err)
      setError(err.message)
    } finally {
      sendingRef.current = false
    }
  }

  const startCamera = async () => {
    setError('')
    setStatus('STARTING')

    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access is unavailable. Please use HTTPS.')

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          aspectRatio: { ideal: 16 / 9 },
          frameRate: { ideal: 30, max: 30 },
        },
        audio: false,
      })

      streamRef.current = stream
      videoRef.current.srcObject = stream
      await videoRef.current.play()

      const response = await fetch(`${API}/api/mobile-camera/start`, { method: 'POST' })
      if (!response.ok) throw new Error(`Backend start failed: ${response.status}`)

      setCameraActive(true)
      intervalRef.current = setInterval(sendFrame, FRAME_UPLOAD_INTERVAL_MS)
    } catch (err) {
      console.error('Camera startup error:', err)
      setError(err.message)
      setStatus('ERROR')

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
        streamRef.current = null
      }
      if (videoRef.current) videoRef.current.srcObject = null

      try {
        await fetch(`${API}/api/mobile-camera/stop`, { method: 'POST' })
      } catch {
        // Backend may not have started.
      }
    }
  }

  const toggleVoice = () => {
    if (!('speechSynthesis' in window)) {
      setError('Voice alerts are not supported by this browser.')
      return
    }

    const enabled = !voiceEnabled
    setVoiceEnabled(enabled)
    lastAnnouncementRef.current = ''
    if (!enabled) {
      window.speechSynthesis.cancel()
      setLatestAnnouncement('Voice alerts are off')
    } else {
      setLatestAnnouncement('Voice alerts enabled. Waiting for obstacle detection.')
      const prompt = new SpeechSynthesisUtterance('Voice alerts enabled')
      prompt.lang = 'en-IN'
      window.speechSynthesis.speak(prompt)
    }
  }

  useEffect(() => {
    return () => {
      clearInterval(intervalRef.current)
      if (streamRef.current) streamRef.current.getTracks().forEach(track => track.stop())
      if ('speechSynthesis' in window) window.speechSynthesis.cancel()
      fetch(`${API}/api/mobile-camera/stop`, { method: 'POST' }).catch(() => {})
    }
  }, [])

  return (
    <main className="mobile-camera-page">
      <header className="mobile-camera-header">
        <h1>SixthSense</h1>
        <p>Mobile Camera Interface</p>
      </header>

      <section className="mobile-camera-card">
        <div className="mobile-camera-status">
          <span className={`status-indicator ${status.toLowerCase()}`} />
          Camera: {status}
        </div>

        <div className="mobile-video-container">
          <video ref={videoRef} autoPlay muted playsInline />
          {!cameraActive && (
            <div className="camera-placeholder">
              <p>Camera is currently stopped</p>
              <p>Start your camera to begin detection.</p>
            </div>
          )}
        </div>

        <canvas ref={canvasRef} hidden />
        {error && <div className="mobile-camera-error">{error}</div>}

        <div className="mobile-camera-controls">
          {!cameraActive ? (
            <button onClick={startCamera}>Start Camera</button>
          ) : (
            <button className="stop-button" onClick={stopCamera}>Stop Camera</button>
          )}
        </div>

        <section className="voice-alert-card" aria-live="polite">
          <div>
            <strong>Voice obstacle alerts</strong>
            <p>{latestAnnouncement}</p>
          </div>
          <button
            className={`voice-toggle ${voiceEnabled ? 'enabled' : ''}`}
            onClick={toggleVoice}
            aria-pressed={voiceEnabled}
          >
            {voiceEnabled ? 'Voice ON' : 'Enable Voice'}
          </button>
        </section>
      </section>

      <footer className="mobile-camera-footer">
        Voice alerts describe detected obstacles and their direction. They are awareness assistance, not safe-route instructions.
        <br />SixthSense Assistive AI
      </footer>
    </main>
  )
}

export default MobileCamera
