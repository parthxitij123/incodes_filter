package com.incodes.tingle_live_filter.filter

import kotlin.math.sqrt

/**
 * A triangle mesh read from a Wavefront OBJ or a binary glTF (.glb), split by material.
 *
 * Only what the 3D accessories need: vertex positions, and the faces of each `usemtl`
 * group (quads and larger polygons are fanned into triangles). Texture coordinates,
 * normals and the .mtl file are ignored — shading is the renderer's job, and it keys its
 * colours off the group name. Normals are rebuilt smooth from the faces.
 */
class ObjModel(
    /** x, y, z per vertex. */
    val positions: FloatArray,
    val groups: List<Group>,
    val orientation: Orientation = Orientation.Y_UP_Z_FRONT,
    /** u, v per vertex (glTF convention, v down), and the colour texture as encoded PNG/JPEG
     *  bytes; both null for a model coloured by material or vertex colour alone. */
    val uvs: FloatArray? = null,
    val texture: ByteArray? = null,
) {
    /** [color] is the material colour when the file carries one (glTF vertex colour), as
     *  r, g, b, a in 0..1; the renderer picks its own look when it is null. */
    class Group(val name: String, val indices: ShortArray, val color: FloatArray? = null, val base: Int = 0)

    /** Which model axes are up and front. Width is always +x. */
    enum class Orientation {
        /** Up is +y, the front of the glasses faces +z (the OBJ). */
        Y_UP_Z_FRONT,

        /** Up is +z, the front faces -y: a Z-up export, arms running toward +y. */
        Z_UP_NEG_Y_FRONT,

        /** Up is -z, the front faces +y, width +x. */
        Z_DOWN_Y_FRONT,
    }

    val vertexCount: Int get() = positions.size / 3

    /** Area-weighted smooth vertex normals over every group. */
    fun smoothNormals(): FloatArray {
        val n = FloatArray(positions.size)
        for (g in groups) {
            val idx = g.indices
            var t = 0
            while (t + 2 < idx.size) {
                val a = g.base + (idx[t].toInt() and 0xFFFF)
                val b = g.base + (idx[t + 1].toInt() and 0xFFFF)
                val c = g.base + (idx[t + 2].toInt() and 0xFFFF)
                val ux = positions[3 * b] - positions[3 * a]
                val uy = positions[3 * b + 1] - positions[3 * a + 1]
                val uz = positions[3 * b + 2] - positions[3 * a + 2]
                val vx = positions[3 * c] - positions[3 * a]
                val vy = positions[3 * c + 1] - positions[3 * a + 1]
                val vz = positions[3 * c + 2] - positions[3 * a + 2]
                val nx = uy * vz - uz * vy
                val ny = uz * vx - ux * vz
                val nz = ux * vy - uy * vx
                for (v in intArrayOf(a, b, c)) {
                    n[3 * v] += nx; n[3 * v + 1] += ny; n[3 * v + 2] += nz
                }
                t += 3
            }
        }
        var i = 0
        while (i < n.size) {
            val l = sqrt(n[i] * n[i] + n[i + 1] * n[i + 1] + n[i + 2] * n[i + 2])
            if (l > 1e-9f) { n[i] /= l; n[i + 1] /= l; n[i + 2] /= l } else { n[i + 2] = 1f }
            i += 3
        }
        return n
    }

    companion object {
        private const val TAG = "UtdVideoFx"

        /** Null on anything structurally wrong; the caller keeps the flat sprite then. */
        fun parse(bytes: ByteArray): ObjModel? {
            return try {
                val pos = ArrayList<Float>(48_000)
                val order = ArrayList<String>()
                val byName = HashMap<String, ArrayList<Short>>()
                var cur = "default"
                var vertexTotal = 0
                String(bytes, Charsets.UTF_8).lineSequence().forEach { raw ->
                    val line = raw.trim()
                    when {
                        line.startsWith("v ") -> {
                            val t = line.split(WS)
                            pos.add(t[1].toFloat()); pos.add(t[2].toFloat()); pos.add(t[3].toFloat())
                            vertexTotal++
                        }
                        line.startsWith("usemtl") -> cur = line.substring(6).trim()
                        line.startsWith("f ") -> {
                            val t = line.split(WS)
                            val ids = IntArray(t.size - 1) { k ->
                                val v = t[k + 1].substringBefore('/').toInt()
                                if (v < 0) vertexTotal + v else v - 1
                            }
                            if (ids.size >= 3) {
                                val list = byName.getOrPut(cur) { order.add(cur); ArrayList() }
                                for (k in 1 until ids.size - 1) {
                                    list.add(ids[0].toShort()); list.add(ids[k].toShort()); list.add(ids[k + 1].toShort())
                                }
                            }
                        }
                    }
                }
                if (vertexTotal < 3 || vertexTotal > 65_535 || order.isEmpty()) return null
                val positions = FloatArray(pos.size) { pos[it] }
                val groups = order.map { name -> byName[name]!!.let { l -> Group(name, ShortArray(l.size) { l[it] }) } }
                ObjModel(positions, groups)
            } catch (e: Exception) {
                android.util.Log.e(TAG, "ObjModel: parse failed", e)
                null
            }
        }

        /**
         * Reads a binary glTF. One group per mesh primitive, named after its mesh; the colour
         * comes from COLOR_0 (first vertex) when present. Node transforms are not applied —
         * the files this is used with are flat. [orientation] says how the file is stored.
         */
        fun parseGlb(bytes: ByteArray, orientation: Orientation): ObjModel? {
            return try {
                val bb = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                if (bb.getInt(0) != 0x46546C67) return null // "glTF"
                val jsonLen = bb.getInt(12)
                val json = org.json.JSONObject(String(bytes, 20, jsonLen, Charsets.UTF_8))
                val binStart = 20 + jsonLen + 8
                val accessors = json.getJSONArray("accessors")
                val views = json.getJSONArray("bufferViews")
                fun reader(i: Int): Triple<Int, Int, org.json.JSONObject> {
                    val a = accessors.getJSONObject(i)
                    val v = views.getJSONObject(a.getInt("bufferView"))
                    val off = binStart + v.optInt("byteOffset", 0) + a.optInt("byteOffset", 0)
                    return Triple(off, a.getInt("count"), a)
                }
                val pos = ArrayList<Float>(48_000)
                val uv = ArrayList<Float>(32_000)
                var anyUv = false
                val groups = ArrayList<Group>()
                val meshes = json.getJSONArray("meshes")
                // The node that carries each mesh may scale and move it; rotation is not applied.
                val nodeOf = HashMap<Int, org.json.JSONObject>()
                json.optJSONArray("nodes")?.let { ns ->
                    for (n in 0 until ns.length()) {
                        val node = ns.getJSONObject(n)
                        if (node.has("mesh")) nodeOf[node.getInt("mesh")] = node
                    }
                }
                for (mi in 0 until meshes.length()) {
                    val mesh = meshes.getJSONObject(mi)
                    val prims = mesh.getJSONArray("primitives")
                    for (pi in 0 until prims.length()) {
                        val prim = prims.getJSONObject(pi)
                        val attrs = prim.getJSONObject("attributes")
                        val (po, pc, _) = reader(attrs.getInt("POSITION"))
                        val base = pos.size / 3
                        val node = nodeOf[mi]
                        val sc = node?.optJSONArray("scale")
                        val tr = node?.optJSONArray("translation")
                        for (k in 0 until pc * 3) {
                            val ax = k % 3
                            var v = bb.getFloat(po + 4 * k)
                            if (sc != null) v *= sc.getDouble(ax).toFloat()
                            if (tr != null) v += tr.getDouble(ax).toFloat()
                            pos.add(v)
                        }
                        if (attrs.has("TEXCOORD_0")) {
                            val (uo, uc, _) = reader(attrs.getInt("TEXCOORD_0"))
                            if (uc == pc) {
                                for (k in 0 until pc * 2) uv.add(bb.getFloat(uo + 4 * k))
                                anyUv = true
                            } else {
                                for (k in 0 until pc * 2) uv.add(0f)
                            }
                        } else {
                            for (k in 0 until pc * 2) uv.add(0f)
                        }
                        val (io, ic, ia) = reader(prim.getInt("indices"))
                        val ct = ia.getInt("componentType")
                        val raw = IntArray(ic) { k ->
                            when (ct) {
                                5125 -> bb.getInt(io + 4 * k)
                                5123 -> bb.getShort(io + 2 * k).toInt() and 0xFFFF
                                else -> bb.get(io + k).toInt() and 0xFF
                            }
                        }
                        var color: FloatArray? = null
                        if (attrs.has("COLOR_0")) {
                            val (co, _, ca) = reader(attrs.getInt("COLOR_0"))
                            val comps = if (ca.getString("type") == "VEC3") 3 else 4
                            val bytesPer = if (ca.getInt("componentType") == 5121) 1 else 4
                            fun c(k: Int) = if (bytesPer == 1) (bb.get(co + k).toInt() and 0xFF) / 255f
                            else bb.getFloat(co + 4 * k)
                            color = floatArrayOf(c(0), c(1), c(2), if (comps == 4) c(3) else 1f)
                        } else if (prim.has("material") && !attrs.has("TEXCOORD_0")) {
                            // A plain material (no texture): its base colour factor.
                            json.optJSONArray("materials")?.optJSONObject(prim.getInt("material"))
                                ?.optJSONObject("pbrMetallicRoughness")?.optJSONArray("baseColorFactor")
                                ?.let { c -> color = FloatArray(4) { c.getDouble(it).toFloat() } }
                        }
                        val name = mesh.optString("name", "mesh$mi") + if (prims.length() > 1) "_$pi" else ""
                        if (pc <= 65_535) {
                            groups.add(Group(name, ShortArray(ic) { raw[it].toShort() }, color, base))
                        } else {
                            // More vertices than a 16-bit index reaches: re-emit the primitive
                            // in chunks, each its own contiguous run of vertices with a base.
                            val rawP = ArrayList(pos.subList(base * 3, pos.size))
                            val rawUv = ArrayList(uv.subList(base * 2, uv.size))
                            pos.subList(base * 3, pos.size).clear()
                            uv.subList(base * 2, uv.size).clear()
                            val local = IntArray(pc) { -1 }
                            val used = ArrayList<Int>()
                            val chunk = ArrayList<Short>()
                            var t = 0
                            fun flush() {
                                if (chunk.isEmpty()) return
                                val cb = pos.size / 3
                                for (v in used) {
                                    pos.add(rawP[3 * v]); pos.add(rawP[3 * v + 1]); pos.add(rawP[3 * v + 2])
                                    uv.add(rawUv[2 * v]); uv.add(rawUv[2 * v + 1])
                                    local[v] = -1
                                }
                                groups.add(Group(name, ShortArray(chunk.size) { chunk[it] }, color, cb))
                                used.clear(); chunk.clear()
                            }
                            while (t + 2 < ic) {
                                var fresh = 0
                                for (q in 0..2) if (local[raw[t + q]] < 0) fresh++
                                if (used.size + fresh > 65_535) flush()
                                for (q in 0..2) {
                                    val v = raw[t + q]
                                    if (local[v] < 0) { local[v] = used.size; used.add(v) }
                                    chunk.add(local[v].toShort())
                                }
                                t += 3
                            }
                            flush()
                        }
                    }
                }
                if (groups.isEmpty()) return null
                var texture: ByteArray? = null
                if (anyUv) texture = colorTexture(json, bytes, binStart)
                ObjModel(
                    FloatArray(pos.size) { pos[it] }, groups, orientation,
                    if (anyUv && texture != null) FloatArray(uv.size) { uv[it] } else null, texture,
                )
            } catch (e: Exception) {
                android.util.Log.e(TAG, "ObjModel: glb parse failed", e)
                null
            }
        }

        /** The first material's colour image, encoded bytes. The glossiness-workflow diffuse
         *  map wins over the metal-rough base colour when both are there (it keeps the
         *  artist's saturation). */
        private fun colorTexture(json: org.json.JSONObject, bytes: ByteArray, binStart: Int): ByteArray? {
            val mats = json.optJSONArray("materials") ?: return null
            if (mats.length() == 0) return null
            val m = mats.getJSONObject(0)
            val tex = m.optJSONObject("extensions")
                ?.optJSONObject("KHR_materials_pbrSpecularGlossiness")
                ?.optJSONObject("diffuseTexture")
                ?: m.optJSONObject("pbrMetallicRoughness")?.optJSONObject("baseColorTexture")
                ?: return null
            val source = json.getJSONArray("textures").getJSONObject(tex.getInt("index")).getInt("source")
            val view = json.getJSONArray("bufferViews")
                .getJSONObject(json.getJSONArray("images").getJSONObject(source).getInt("bufferView"))
            val off = binStart + view.optInt("byteOffset", 0)
            return bytes.copyOfRange(off, off + view.getInt("byteLength"))
        }

        private val WS = Regex("\\s+")
    }
}
