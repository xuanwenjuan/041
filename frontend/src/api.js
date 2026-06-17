import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

export const trainingAPI = {
  start: (totalEpisodes = 1000, saveInterval = 100) =>
    api.post('/training/start', { total_episodes: totalEpisodes, save_interval: saveInterval }),
  pause: () => api.post('/training/pause'),
  resume: () => api.post('/training/resume'),
  stop: () => api.post('/training/stop'),
  status: () => api.get('/training/status'),
  simulate: (maxSteps = 24) =>
    api.post('/training/simulate', { max_steps: maxSteps }),
  history: (limit = 100) => api.get(`/training/history?limit=${limit}`)
}

export const inferenceAPI = {
  getActions: (observations, deterministic = true) =>
    api.post('/inference/actions', { observations, deterministic }),
  getPowerFlow: (step = 0) => api.get(`/inference/powerflow?step=${step}`),
  resetEnv: () => api.get('/inference/environment/reset'),
  stepEnv: (actions) => api.post('/inference/environment/step', actions)
}

export const modelAPI = {
  list: (prefix = '') => api.get(`/models?prefix=${prefix}`),
  runs: () => api.get('/models/runs'),
  load: (runId, episode) =>
    api.post('/models/load', { run_id: runId, episode }),
  delete: (objectName) => api.delete(`/models/${objectName}`)
}

export const systemAPI = {
  status: () => api.get('/system/status'),
  topology: () => api.get('/system/topology'),
  agents: () => api.get('/system/agents'),
  queryMetrics: (measurement, field, minutes = 5) =>
    api.post('/system/metrics/query', { measurement, field, minutes })
}

export function getRealtimeWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = window.location.hostname
  const wsPort = 8000
  return new WebSocket(`${protocol}//${host}:${wsPort}/system/ws/realtime`)
}

export default api
