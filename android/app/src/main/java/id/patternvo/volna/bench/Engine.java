package id.patternvo.volna.bench;

final class Engine {
    private Engine() {}
    static { System.loadLibrary("volna"); }
    static native long create(String target, String draft, String ids, int threads);
    static native String generate(long handle, String prompt, String plan, int mode, int cap, int width);
    static native void destroy(long handle);
    static native void interrupt();
}
