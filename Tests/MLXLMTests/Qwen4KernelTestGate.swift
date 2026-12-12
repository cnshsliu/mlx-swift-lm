import Foundation

/// These kernel tests flip process-wide switches (`isEnabled` on
/// `RowExactQMV`, `Qwen4VerifyQMM`, `Qwen4AttnFused`, and the gather gates) that
/// every test in the target shares. Swift Testing runs top-level tests in
/// parallel, and one test's `defer` restore makes another's launch decline - or,
/// with the Metal kernel caches being built and torn down concurrently, crashes
/// the whole test process. Every test that touches those switches holds this
/// lock for its body.
enum Qwen4KernelTestGate {
    private static let lock = NSLock()

    /// Take the gate; call `leave()` from a `defer`.
    static func enter() { lock.lock() }
    static func leave() { lock.unlock() }
}
