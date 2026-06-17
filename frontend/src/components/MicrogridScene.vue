<template>
  <div ref="containerRef" class="scene-container"></div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls'

const props = defineProps({
  powerFlow: {
    type: Object,
    default: () => ({ nodes: [], lines: [] })
  },
  topology: {
    type: Object,
    default: () => ({ nodes: [], lines: [] })
  }
})

const containerRef = ref(null)
let scene, camera, renderer, controls
let nodeMeshes = {}
let lineMeshes = {}
let labelSprites = {}
let animationId = null
let powerFlowData = { nodes: [], lines: [] }

const NODE_TYPES = {
  pv: { color: 0xFFD700, size: 0.6, shape: 'sphere' },
  bess: { color: 0x00CED1, size: 0.6, shape: 'box' },
  diesel: { color: 0x808080, size: 0.6, shape: 'cylinder' },
  load: { color: 0xFF6347, size: 0.5, shape: 'octahedron' },
  grid: { color: 0x4169E1, size: 0.7, shape: 'icosahedron' },
  bus: { color: 0x32CD32, size: 0.4, shape: 'sphere' }
}

function createLabel(text, position) {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 64
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = 'rgba(0, 0, 0, 0.8)'
  ctx.fillRect(0, 0, 256, 64)
  ctx.font = 'bold 24px Arial'
  ctx.fillStyle = '#ffffff'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, 128, 32)

  const texture = new THREE.CanvasTexture(canvas)
  const spriteMaterial = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false
  })
  const sprite = new THREE.Sprite(spriteMaterial)
  sprite.position.copy(position)
  sprite.position.y += 1.0
  sprite.scale.set(2.0, 0.5, 1.0)
  return sprite
}

function createNodeMesh(node) {
  const typeConfig = NODE_TYPES[node.type] || NODE_TYPES.bus
  let geometry
  switch (typeConfig.shape) {
    case 'box':
      geometry = new THREE.BoxGeometry(typeConfig.size, typeConfig.size, typeConfig.size)
      break
    case 'cylinder':
      geometry = new THREE.CylinderGeometry(typeConfig.size / 2, typeConfig.size / 2, typeConfig.size, 16)
      break
    case 'octahedron':
      geometry = new THREE.OctahedronGeometry(typeConfig.size)
      break
    case 'icosahedron':
      geometry = new THREE.IcosahedronGeometry(typeConfig.size)
      break
    default:
      geometry = new THREE.SphereGeometry(typeConfig.size, 32, 32)
  }
  const material = new THREE.MeshPhongMaterial({
    color: typeConfig.color,
    emissive: typeConfig.color,
    emissiveIntensity: 0.3,
    shininess: 80
  })
  const mesh = new THREE.Mesh(geometry, material)
  const pos = node.position || [0, 0, 0]
  mesh.position.set(pos[0], pos[1], pos[2])
  mesh.userData = { id: node.id, type: node.type, label: node.label }
  return mesh
}

function createLineMesh(line, nodeMap) {
  const fromNode = nodeMap[line.from]
  const toNode = nodeMap[line.to]
  if (!fromNode || !toNode) return null

  const fromPos = fromNode.position || [0, 0, 0]
  const toPos = toNode.position || [0, 0, 0]
  const start = new THREE.Vector3(fromPos[0], fromPos[1], fromPos[2])
  const end = new THREE.Vector3(toPos[0], toPos[1], toPos[2])

  const points = [start, end]
  const geometry = new THREE.BufferGeometry().setFromPoints(points)
  const material = new THREE.LineBasicMaterial({
    color: 0x888888,
    linewidth: 2,
    transparent: true,
    opacity: 0.8
  })
  const lineObj = new THREE.Line(geometry, material)
  lineObj.userData = { id: line.id, from: line.from, to: line.to }
  return lineObj
}

function powerToColor(power, voltage = 1.0) {
  const normalizedPower = Math.tanh(Math.abs(power) / 100)
  let hue
  if (power > 10) {
    hue = 0.33 - normalizedPower * 0.33
  } else if (power < -10) {
    hue = 0.0 + normalizedPower * 0.17
  } else {
    hue = 0.5
  }
  const saturation = 0.6 + Math.abs(normalizedPower) * 0.4
  const lightness = 0.4 + (voltage - 1.0) * 0.3
  return new THREE.Color().setHSL(hue, saturation, Math.max(0.2, Math.min(0.8, lightness)))
}

function initScene() {
  const container = containerRef.value
  const width = container.clientWidth
  const height = container.clientHeight

  scene = new THREE.Scene()
  scene.background = new THREE.Color(0x0a0a1a)
  scene.fog = new THREE.FogExp2(0x0a0a1a, 0.02)

  camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000)
  camera.position.set(0, 5, 10)

  renderer = new THREE.WebGLRenderer({ antialias: true })
  renderer.setSize(width, height)
  renderer.setPixelRatio(window.devicePixelRatio)
  renderer.shadowMap.enabled = true
  container.appendChild(renderer.domElement)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.05
  controls.minDistance = 3
  controls.maxDistance = 30
  controls.maxPolarAngle = Math.PI / 2.1

  const ambientLight = new THREE.AmbientLight(0x404060, 0.6)
  scene.add(ambientLight)

  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8)
  dirLight.position.set(5, 10, 5)
  dirLight.castShadow = true
  scene.add(dirLight)

  const pointLight1 = new THREE.PointLight(0x00aaff, 0.5, 20)
  pointLight1.position.set(-5, 3, -5)
  scene.add(pointLight1)

  const pointLight2 = new THREE.PointLight(0xff6600, 0.3, 20)
  pointLight2.position.set(5, 3, 5)
  scene.add(pointLight2)

  const gridHelper = new THREE.GridHelper(20, 20, 0x224466, 0x112233)
  gridHelper.position.y = -2
  scene.add(gridHelper)

  if (props.topology && props.topology.nodes) {
    buildTopology(props.topology)
  }
}

function buildTopology(topology) {
  Object.values(nodeMeshes).forEach(m => scene.remove(m))
  Object.values(lineMeshes).forEach(m => scene.remove(m))
  Object.values(labelSprites).forEach(s => scene.remove(s))
  nodeMeshes = {}
  lineMeshes = {}
  labelSprites = {}

  const nodeMap = {}
  topology.nodes.forEach(node => {
    nodeMap[node.id] = node
    const mesh = createNodeMesh(node)
    nodeMeshes[node.id] = mesh
    scene.add(mesh)

    const label = createLabel(node.label || node.id, mesh.position)
    labelSprites[node.id] = label
    scene.add(label)
  })

  topology.lines.forEach(line => {
    const lineMesh = createLineMesh(line, nodeMap)
    if (lineMesh) {
      lineMeshes[line.id] = lineMesh
      scene.add(lineMesh)
    }
  })
}

function updateVisualization(pf) {
  if (!pf || !pf.nodes) return
  powerFlowData = pf

  pf.nodes.forEach(node => {
    const mesh = nodeMeshes[node.id]
    if (mesh && mesh.material) {
      const color = powerToColor(node.power, node.voltage)
      mesh.material.color.copy(color)
      mesh.material.emissive.copy(color)
      mesh.material.emissiveIntensity = 0.2 + Math.min(0.6, Math.abs(node.power) / 200)
    }
  })

  pf.lines.forEach(line => {
    const lineMesh = lineMeshes[line.id]
    if (lineMesh && lineMesh.material) {
      const color = powerToColor(line.power, 1.0)
      lineMesh.material.color.copy(color)
      lineMesh.material.opacity = 0.6 + Math.min(0.4, Math.abs(line.power) / 150)
    }
  })
}

function animate() {
  animationId = requestAnimationFrame(animate)
  const time = Date.now() * 0.001

  Object.keys(nodeMeshes).forEach(id => {
    const mesh = nodeMeshes[id]
    if (mesh.userData.type === 'pv') {
      mesh.rotation.y = time * 0.5
    } else if (mesh.userData.type === 'diesel') {
      mesh.rotation.y = time * 1.0
    } else if (mesh.userData.type === 'bess') {
      const pulse = 1 + Math.sin(time * 2) * 0.05
      mesh.scale.setScalar(pulse)
    } else {
      mesh.position.y = mesh.position.y * 0 + (mesh.userData.type === 'bus' ? 0 : 0)
    }
  })

  controls.update()
  renderer.render(scene, camera)
}

function onResize() {
  if (!containerRef.value || !camera || !renderer) return
  const width = containerRef.value.clientWidth
  const height = containerRef.value.clientHeight
  camera.aspect = width / height
  camera.updateProjectionMatrix()
  renderer.setSize(width, height)
}

watch(() => props.powerFlow, (newVal) => {
  updateVisualization(newVal)
}, { deep: true })

watch(() => props.topology, (newVal) => {
  if (newVal && newVal.nodes && scene) {
    buildTopology(newVal)
  }
}, { deep: true })

onMounted(() => {
  initScene()
  animate()
  window.addEventListener('resize', onResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', onResize)
  if (animationId) cancelAnimationFrame(animationId)
  if (renderer && containerRef.value) {
    containerRef.value.removeChild(renderer.domElement)
    renderer.dispose()
  }
})
</script>

<style scoped>
.scene-container {
  width: 100%;
  height: 100%;
  position: relative;
}
</style>
