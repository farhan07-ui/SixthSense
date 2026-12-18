
import { useState, useRef, useEffect } from 'react'
import './App.css'
import MobileCamera from './MobileCamera.jsx'

// Use the Vite same-origin proxy for HTTP and WebSocket traffic.
const API = ''

const WS_PROTOCOL = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
const WS = `${WS_PROTOCOL}//${window.location.host}/ws/monitor`
const DETECTION_WS = `${WS_PROTOCOL}//${window.location.host}/ws/detections`

function Dashboard() {
  const [data, setData] = useState({
    version: '1.0',
    timestamp: new Date().toISOString(),
    objects: [],
    movement_warning: 'WAITING FOR DETECTION'
  })

  const [backendStatus, setBackendStatus] = useState('CONNECTING')
  const [cameraStatus, setCameraStatus] = useState('STOPPED')
  const [backgroundDetection, setBackgroundDetection] = useState(false)
  const [monitorConnections, setMonitorConnections] = useState(0)
  const [detectionHistory, setDetectionHistory] = useState([])
  const [activeTab, setActiveTab] = useState('Overview')
  const [cameraError, setCameraError] = useState('')
  const [loading, setLoading] = useState(false)

  const wsRef = useRef(null)

  const cameraActive = cameraStatus === 'RUNNING' ||
    cameraStatus === 'STARTING'

  // Update camera status from backend
  const updateStatus = (result) => {
    if (result.status) {
      setCameraStatus(result.status)
    }

    if (typeof result.background_detection === 'boolean') {
      setBackgroundDetection(result.background_detection)
    }

    if (typeof result.monitor_connections === 'number') {
      setMonitorConnections(result.monitor_connections)
    }

    if (result.error) {
      setCameraError(result.error)
    } else if (result.status !== 'ERROR') {
      setCameraError('')
    }
  }

  // Connect to backend monitoring WebSocket
  useEffect(() => {
    let socket
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      if (cancelled) return

      socket = new WebSocket(WS)
      wsRef.current = socket

      socket.onopen = () => {
        setBackendStatus('CONNECTED')
      }

      socket.onmessage = (event) => {
        try {
          const result = JSON.parse(event.data)

          if (result.type === 'status') {
            updateStatus(result)
            return
          }

          // Detection events are consumed from the validated /ws/detections stream.
        } catch (error) {
          console.error('Monitoring data error:', error)
        }
      }

      socket.onerror = () => {
        setBackendStatus('ERROR')
      }

      socket.onclose = () => {
        if (wsRef.current === socket) {
          wsRef.current = null
        }

        if (!cancelled) {
          setBackendStatus('DISCONNECTED')
          reconnectTimer = setTimeout(connect, 3000)
        }
      }
    }

    // Fetch initial backend status
    const fetchStatus = async () => {
      try {
        const response = await fetch(`${API}/api/detection/status`)

        if (!response.ok) {
          throw new Error('Unable to fetch backend status.')
        }

        updateStatus(await response.json())
        setBackendStatus('CONNECTED')
      } catch (error) {
        console.error(error)
        setBackendStatus('DISCONNECTED')
      }
    }

    fetchStatus()
    connect()

    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)

      if (socket && (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      )) {
        socket.close()
      }

      wsRef.current = null
    }
  }, [])

  // Consume the versioned, schema-validated detection stream.
  useEffect(() => {
    let socket
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      if (cancelled) return

      socket = new WebSocket(DETECTION_WS)

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data)
          const timestamp = new Date(payload.timestamp * 1000).toISOString()
          const objects = Array.isArray(payload.detections)
            ? payload.detections.map(item => ({
                name: item.object,
                confidence: item.confidence,
                direction: item.direction,
                relative_depth: item.relative_depth,
                distance_level: item.distance_level,
                priority_score: item.priority_score,
                priority_rank: item.priority_rank,
                priority: item.priority,
                is_primary: item.is_primary,
                bbox: item.bbox,
                alert: item.alert
              }))
            : []

          const updatedData = {
            version: payload.schema_version || '1.0',
            timestamp,
            objects,
            movement_warning: payload.movement_warning || 'NO WARNING',
            directional_summary: payload.directional_summary || {}
          }

          setData(updatedData)
          setDetectionHistory(previous => [
            {
              timestamp,
              objects,
              movement_warning: updatedData.movement_warning
            },
            ...previous
          ].slice(0, 50))
        } catch (error) {
          console.error('Validated detection data error:', error)
        }
      }

      socket.onerror = () => {
        console.error('Validated detection WebSocket error')
      }

      socket.onclose = () => {
        if (!cancelled) {
          reconnectTimer = setTimeout(connect, 3000)
        }
      }
    }

    connect()

    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)
      if (socket && (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      )) {
        socket.close()
      }
    }
  }, [])

  // Start Python camera service
  const startDetection = async () => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/start`, {
        method: 'POST'
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to start detection.')
      }

      updateStatus(result)
      setCameraStatus(result.status || 'STARTING')
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Stop Python camera service
  const stopDetection = async () => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/stop`, {
        method: 'POST'
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to stop detection.')
      }

      updateStatus(result)
      setCameraStatus(result.status || 'STOPPED')

      setData(previous => ({
        ...previous,
        objects: [],
        movement_warning: 'DETECTION STOPPED'
      }))
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Enable or disable background detection
  const toggleBackgroundDetection = async (enabled) => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/background`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ enabled })
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to update background mode.')
      }

      setBackgroundDetection(result.background_detection)

      if (result.camera) {
        updateStatus(result.camera)
      }
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Clear displayed detection results
  const refreshData = () => {
    setData({
      version: '1.0',
      timestamp: new Date().toISOString(),
      objects: [],
      movement_warning: cameraActive
        ? 'WAITING FOR DETECTION'
        : 'DETECTION STOPPED'
    })
  }

  const primaryObject = data.objects.find(obj => obj.is_primary)

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">S</div>
          <div>
            <h2>SixthSense</h2>
            <span>ASSISTIVE AI</span>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>

        {['Overview', 'Detection History', 'System Status'].map(item => (
          <button
            key={item}
            className={`nav-item ${activeTab === item ? 'active' : ''}`}
            onClick={() => setActiveTab(item)}
          >
            {item === 'Overview' ? '◈' :
              item === 'Detection History' ? '◷' : '⚙'}
            <span>{item}</span>
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="connection">
            <span className="status-dot"></span>
            <div>
              <strong>System Online</strong>
              <small>Python monitoring mode</small>
            </div>
          </div>
          <p>SixthSense v1.0.0</p>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="breadcrumb">SIXTHSENSE / DASHBOARD</p>
            <h1>{activeTab}</h1>
          </div>

          <div className="top-actions">
            <span className="live-indicator">
              <span className="status-dot"></span>
              {backendStatus}
            </span>
            <div className="avatar">SS</div>
          </div>
        </header>

        {/* OVERVIEW */}
        {activeTab === 'Overview' && (
          <>
            <section className="welcome">
              <div>
                <h2>AI Vision Monitoring</h2>
                <p>
                  Real-time obstacle awareness and intelligent
                  navigation assistance.
                </p>
              </div>

              <button className="refresh-btn" onClick={refreshData}>
                ↻ Clear Data
              </button>
            </section>

            {/* STATISTICS */}
            <section className="stats-grid">
              <div className="stat-card">
                <span>Total Objects</span>
                <h2>{data.objects.length}</h2>
                <small>Detected objects</small>
              </div>

              <div className="stat-card">
                <span>Closest Obstacle</span>
                <h2>{primaryObject?.name || 'None'}</h2>
                <small>{primaryObject?.distance_level || 'UNKNOWN'}</small>
              </div>

              <div className="stat-card">
                <span>Primary Direction</span>
                <h2>{primaryObject?.direction || 'NONE'}</h2>
                <small>Highest priority obstacle</small>
              </div>

              <div className="stat-card warning-card">
                <span>Movement Status</span>
                <h2>{data.movement_warning}</h2>
                <small>Navigation warning</small>
              </div>
            </section>

            {/* CAMERA MONITORING AND WARNING */}
            <section className="dashboard-grid">

              <div className="panel camera-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Camera Monitoring</h3>
                    <p>Python camera service</p>
                  </div>

                  <span className="demo-tag">
                    {cameraStatus}
                  </span>
                </div>

                <div className="camera-screen">
                  <div className="camera-overlay">
                    <span>CAM 01</span>
                    <span>
                      {cameraActive ? '● RUNNING' : '● STOPPED'}
                    </span>
                  </div>

                  <div className="camera-placeholder">
                    {cameraActive ? (
                      <img
                        src={`${API}/api/camera/stream`}
                        alt="Live webcam preview"
                        className="live-camera-feed"
                      />
                    ) : (
                      <>
                        <div className="camera-icon">◉</div>
                        <h3>Camera Standby</h3>
                        <p>Start detection to activate the camera service.</p>
                      </>
                    )}
                  </div>

                  <div className="camera-footer">
                    <span>AI VISION SYSTEM</span>
                    <span>
                      {cameraActive ? 'CAMERA CONNECTED' : 'WAITING FOR CAMERA'}
                    </span>
                  </div>
                </div>

                <div className="camera-controls">
                  {!cameraActive ? (
                    <button
                      className="start-camera"
                      onClick={startDetection}
                      disabled={loading}
                    >
                      ▶ Start Detection
                    </button>
                  ) : (
                    <button
                      className="stop-camera"
                      onClick={stopDetection}
                      disabled={loading}
                    >
                      ■ Stop Detection
                    </button>
                  )}

                  {cameraError && (
                    <p className="camera-error">{cameraError}</p>
                  )}
                </div>

                <div className="camera-info">
                  <span>Detection Engine</span>
                  <strong>YOLO + Depth Anything V2</strong>
                </div>

                <div className="camera-info">
                  <span>Background Detection</span>
                  <label>
                    <input
                      type="checkbox"
                      checked={backgroundDetection}
                      onChange={event =>
                        toggleBackgroundDetection(event.target.checked)
                      }
                      disabled={loading}
                    />
                    <strong>
                      {backgroundDetection ? 'Enabled' : 'Disabled'}
                    </strong>
                  </label>
                </div>

                <div className="camera-info">
                  <span>Camera Service</span>
                  <strong>{cameraStatus}</strong>
                </div>
              </div>

              {/* MOVEMENT WARNING */}
              <div className="panel warning-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Movement Alert</h3>
                    <p>Overall navigation status</p>
                  </div>
                  <span className="warning-symbol">!</span>
                </div>

                <div className="warning-display">
                  <span className="warning-label">CURRENT STATUS</span>
                  <h2>{data.movement_warning}</h2>
                  <p>Exercise caution while moving.</p>
                </div>

                <div className="direction-section">
                  <h4>Obstacle Directions</h4>

                  <div className="direction-grid">
                    {['LEFT', 'CENTRE', 'RIGHT'].map(direction => {
                      const detected = data.objects.some(
                        obj => obj.direction === direction
                      )

                      return (
                        <div
                          key={direction}
                          className={`direction-box ${detected ? 'detected' : ''}`}
                        >
                          <span>
                            {direction === 'LEFT' ? '←' :
                              direction === 'RIGHT' ? '→' : '↑'}
                          </span>
                          <small>{direction}</small>
                          <strong>
                            {detected ? 'DETECTED' : 'CLEAR'}
                          </strong>
                        </div>
                      )
                    })}
                  </div>
                </div>
              </div>
            </section>

            {/* DETECTED OBJECTS */}
            <section className="panel objects-panel">
              <div className="panel-heading">
                <div>
                  <h3>Detected Objects</h3>
                  <p>Prioritised obstacle information</p>
                </div>

                <span className="count-tag">
                  {data.objects.length} OBJECTS
                </span>
              </div>

              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>OBJECT</th>
                      <th>CONFIDENCE</th>
                      <th>DIRECTION</th>
                      <th>DISTANCE</th>
                      <th>PRIORITY</th>
                      <th>RANK</th>
                    </tr>
                  </thead>

                  <tbody>
                    {data.objects.length > 0 ? (
                      data.objects.map((obj, index) => (
                        <tr key={`${obj.name}-${index}`}>
                          <td>
                            <strong>{obj.name}</strong>
                            {obj.is_primary && (
                              <span className="primary-tag">PRIMARY</span>
                            )}
                          </td>

                          <td>
                            {((obj.confidence || 0) * 100).toFixed(0)}%
                          </td>

                          <td>{obj.direction}</td>

                          <td>
                            <span className={`distance ${(obj.distance_level || 'unknown').toLowerCase()}`}>
                              {obj.distance_level || 'UNKNOWN'}
                            </span>
                          </td>

                          <td>{obj.priority_score ?? '—'} / 3</td>
                          <td>#{obj.priority_rank ?? '—'}</td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan="6">
                          No obstacles detected yet.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            {/* DETECTION ALERTS */}
            <section className="panel alerts-panel">
              <div className="panel-heading">
                <div>
                  <h3>Detection Alerts</h3>
                  <p>Obstacle-specific notifications</p>
                </div>
              </div>

              {data.objects.length > 0 ? (
                data.objects.map((obj, index) => (
                  <div className="alert-row" key={index}>
                    <span className={`alert-dot ${(obj.distance_level || 'unknown').toLowerCase()}`}></span>

                    <div>
                      <strong>
                        {obj.alert || `${obj.name} detected`}
                      </strong>
                      <p>
                        {obj.name} detected in {obj.direction?.toLowerCase()} direction
                      </p>
                    </div>

                    <span className="alert-rank">
                      #{obj.priority_rank ?? '—'}
                    </span>
                  </div>
                ))
              ) : (
                <p>No active detection alerts.</p>
              )}
            </section>
          </>
        )}

        {/* DETECTION HISTORY */}
        {activeTab === 'Detection History' && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Detection History</h3>
                <p>Live detection records from the backend</p>
              </div>

              <span className="count-tag">
                {detectionHistory.length} RECORDS
              </span>
            </div>

            {detectionHistory.length > 0 ? (
              detectionHistory.map((record, index) => (
                <div key={`${record.timestamp}-${index}`}>
                  <div className="alert-row">
                    <span className="status-dot"></span>

                    <div>
                      <strong>{record.movement_warning}</strong>

                      <p>
                        {new Date(record.timestamp).toLocaleTimeString()}
                        {' · '}
                        {record.objects.length} objects detected
                      </p>

                      {record.objects.map((obj, objectIndex) => (
                        <p key={objectIndex}>
                          {obj.name} — {obj.distance_level} — {obj.direction}
                          {' · '}
                          Confidence: {((obj.confidence || 0) * 100).toFixed(0)}%
                        </p>
                      ))}
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <p>No detection history available. Start detection to begin.</p>
            )}
          </section>
        )}

        {/* SYSTEM STATUS */}
        {activeTab === 'System Status' && (
          <section className="panel">
            <h3>System Information</h3>

            <div className="system-row">
              <span>Dashboard</span>
              <strong>Online</strong>
            </div>

            <div className="system-row">
              <span>Data Source</span>
              <strong>Live Backend WebSocket</strong>
            </div>

            <div className="system-row">
              <span>Backend API</span>
              <strong>{backendStatus}</strong>
            </div>

            <div className="system-row">
              <span>Camera</span>
              <strong>{cameraStatus}</strong>
            </div>

            <div className="system-row">
              <span>Background Detection</span>
              <strong>{backgroundDetection ? 'Enabled' : 'Disabled'}</strong>
            </div>

            <div className="system-row">
              <span>Dashboard Connections</span>
              <strong>{monitorConnections}</strong>
            </div>

            <div className="system-row">
              <span>AI Engine</span>
              <strong>YOLO + Depth Anything V2</strong>
            </div>

            <div className="system-row">
              <span>Data Version</span>
              <strong>{data.version}</strong>
            </div>

            <div className="system-row">
              <span>Detection History</span>
              <strong>{detectionHistory.length} Records</strong>
            </div>
          </section>
        )}

        <footer className="footer">
          <span>© 2026 SixthSense Assistive Technology</span>
          <span>
            Last updated: {new Date(data.timestamp).toLocaleTimeString()}
          </span>
        </footer>

      </main>
    </div>
  )
}

function App() {
  const isMobileDevice = /Android|iPhone|iPad|iPod|Mobile/i.test(
    navigator.userAgent
  )

  if (isMobileDevice || window.location.pathname === '/camera') {
    return <MobileCamera />
  }

  return <Dashboard />
}

export default App
