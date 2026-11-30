package com.incodes.tingle_live_filter.filter

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface

/**
 * A private, off-screen EGL context for ONE worker thread.
 *
 * The TFLite GPU delegate is created and must be run on a thread that has a GL context current. That used to be
 * libwebrtc's camera thread, so the delegate build (several seconds on a Pixel 3) and every inference stalled the
 * camera. The face-mesh worker owns this context instead, so inference never touches the capture thread.
 *
 * Not shared with libwebrtc's contexts: nothing is exchanged through GL, the worker reads a CPU bitmap.
 */
internal class OffscreenEgl {
    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var surface: EGLSurface = EGL14.EGL_NO_SURFACE

    /** Create the context and make it current on the CALLING thread. False leaves the thread without GL (the delegate then falls back to CPU). */
    fun makeCurrent(): Boolean {
        for (renderable in intArrayOf(EGL_OPENGL_ES3_BIT, EGL14.EGL_OPENGL_ES2_BIT)) {
            if (tryCreate(renderable)) return true
            release()
        }
        return false
    }

    private fun tryCreate(renderableBit: Int): Boolean {
        val dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (dpy == EGL14.EGL_NO_DISPLAY) return false
        val version = IntArray(2)
        if (!EGL14.eglInitialize(dpy, version, 0, version, 1)) return false
        display = dpy

        val configAttribs = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, renderableBit,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        if (!EGL14.eglChooseConfig(dpy, configAttribs, 0, configs, 0, 1, count, 0) || count[0] < 1) return false
        val config = configs[0] ?: return false

        val glVersion = if (renderableBit == EGL_OPENGL_ES3_BIT) 3 else 2
        context = EGL14.eglCreateContext(dpy, config, EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, glVersion, EGL14.EGL_NONE), 0)
        if (context == EGL14.EGL_NO_CONTEXT) return false
        surface = EGL14.eglCreatePbufferSurface(dpy, config, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        if (surface == EGL14.EGL_NO_SURFACE) return false
        return EGL14.eglMakeCurrent(dpy, surface, surface, context)
    }

    /** Detach from the calling thread and free everything. Safe to call twice. */
    fun release() {
        if (display != EGL14.EGL_NO_DISPLAY) {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
        }
        surface = EGL14.EGL_NO_SURFACE
        context = EGL14.EGL_NO_CONTEXT
        display = EGL14.EGL_NO_DISPLAY // never eglTerminate: the display is process-wide and shared with libwebrtc
    }

    private companion object {
        const val EGL_OPENGL_ES3_BIT = 0x0040 // EGL_OPENGL_ES3_BIT_KHR
    }
}
