import XCTest
@testable import Speechless

final class ModelFilesTests: XCTestCase {
    /// The signed build must be self-contained, even with no Application Support folder.
    func testBundledReaderIncludesAllOfflineAssets() throws {
        guard let folder = ProcessInfo.processInfo.environment["SPEECHLESS_TEST_FLARE_DIR"] else {
            throw XCTSkip("Set SPEECHLESS_TEST_FLARE_DIR to the staged app’s Resources/FLARE folder.")
        }
        let directory = URL(fileURLWithPath: folder, isDirectory: true)
        let expected: Set<String> = ["manifest.json", "LICENSE", "encoder.safetensors",
                                     "decoder.safetensors", "dict.wrd.txt", "landmarks.task",
                                     "polish.model", "polish.onnx"]
        let files = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        XCTAssertEqual(Set(files.filter { !$0.hasPrefix(".") && $0 != "flare.sha256" && $0 != "README.md" }), expected)
        for name in expected {
            let file = directory.appending(path: name)
            let values = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            XCTAssertEqual(values.isRegularFile, true, name)
            XCTAssertEqual(values.isSymbolicLink, false, name)
            XCTAssertGreaterThan(values.fileSize ?? 0, 0, name)
        }
        let manifest = try Data(contentsOf: directory.appending(path: "manifest.json"))
        let info = try XCTUnwrap(JSONSerialization.jsonObject(with: manifest) as? [String: Any])
        XCTAssertEqual(info["name"] as? String, "flare-large-pl")
        XCTAssertEqual(info["language"] as? String, "pl")
        XCTAssertEqual(info["decoder"] as? String, "small")
    }
}
