// macOS Vision 으로 이미지의 글자를 읽어 줄 단위로 출력한다 (OCR 기준선).
// 사용: swift tools/vision_ocr.swift <image>
// 같은 줄(세로 위치가 비슷한 글자 상자)은 왼쪽부터 " | " 로 잇는다.
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count == 2,
      let image = NSImage(contentsOfFile: CommandLine.arguments[1]),
      let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write("usage: vision_ocr <image>\n".data(using: .utf8)!)
    exit(2)
}
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["ko-KR", "en-US"]
request.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg, options: [:]).perform([request])

struct Box { let text: String; let x: CGFloat; let y: CGFloat; let h: CGFloat }
let boxes = (request.results ?? []).compactMap { obs -> Box? in
    guard let top = obs.topCandidates(1).first else { return nil }
    let b = obs.boundingBox
    return Box(text: top.string, x: b.minX, y: b.midY, h: b.height)
}.sorted { $0.y > $1.y }

var lines: [[Box]] = []
for box in boxes {
    if let last = lines.last, let ref = last.first, abs(ref.y - box.y) < max(ref.h, box.h) * 0.6 {
        lines[lines.count - 1].append(box)
    } else {
        lines.append([box])
    }
}
for line in lines {
    print(line.sorted { $0.x < $1.x }.map { $0.text }.joined(separator: " | "))
}
