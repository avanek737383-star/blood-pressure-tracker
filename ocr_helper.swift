import Foundation
import Vision
import ImageIO
import CoreGraphics

struct Observation: Codable {
    var text: String
    var confidence: Float
    var y: Double // normalized Y (0 at bottom, 1 at top in Vision)
    var x: Double
    var height: Double
}

struct OCRResult: Codable {
    var timestamp: String?
    var timestampSource: String?
    var lines: [String]
    var observations: [Observation]
}

func extractTimestamp(from url: URL) -> (String?, String?) {
    guard let imageSource = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        return (nil, nil)
    }
    
    if let properties = CGImageSourceCopyPropertiesAtIndex(imageSource, 0, nil) as? [CFString: Any] {
        if let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any] {
            if let dtOriginal = exif[kCGImagePropertyExifDateTimeOriginal] as? String {
                return (formatDateString(dtOriginal), "EXIF DateTimeOriginal")
            }
            if let dtDigitized = exif[kCGImagePropertyExifDateTimeDigitized] as? String {
                return (formatDateString(dtDigitized), "EXIF DateTimeDigitized")
            }
        }
        if let tiff = properties[kCGImagePropertyTIFFDictionary] as? [CFString: Any] {
            if let dtTiff = tiff[kCGImagePropertyTIFFDateTime] as? String {
                return (formatDateString(dtTiff), "TIFF DateTime")
            }
        }
    }
    
    // Fallback: check file creation date or modification date
    if let fileAttrs = try? FileManager.default.attributesOfItem(atPath: url.path),
       let creationDate = fileAttrs[.creationDate] as? Date {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return (formatter.string(from: creationDate), "File Creation Date")
    }
    
    return (nil, nil)
}

func formatDateString(_ raw: String) -> String {
    // Standard EXIF format is "YYYY:MM:DD HH:MM:SS"
    let parts = raw.components(separatedBy: " ")
    if parts.count == 2 {
        let datePart = parts[0].replacingOccurrences(of: ":", with: "-")
        return "\(datePart) \(parts[1])"
    }
    return raw
}

guard CommandLine.arguments.count > 1 else {
    fputs("Usage: ocr_helper <image-path>\n", stderr)
    exit(1)
}

let imagePath = CommandLine.arguments[1]
let fileURL = URL(fileURLWithPath: imagePath)

guard let imageSource = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
    fputs("Error: Could not load image at \(imagePath)\n", stderr)
    exit(1)
}

let (extractedTime, timeSource) = extractTimestamp(from: fileURL)

var observations: [Observation] = []
var lines: [String] = []

let request = VNRecognizeTextRequest { req, error in
    if let error = error {
        fputs("Vision error: \(error.localizedDescription)\n", stderr)
        return
    }
    guard let results = req.results as? [VNRecognizedTextObservation] else { return }
    
    for observation in results {
        guard let candidate = observation.topCandidates(1).first else { continue }
        let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            lines.append(text)
            let box = observation.boundingBox
            observations.append(Observation(
                text: text,
                confidence: candidate.confidence,
                y: Double(box.origin.y),
                x: Double(box.origin.x),
                height: Double(box.size.height)
            ))
        }
    }
}

// Revision 2 is fast, highly accurate on digits, and doesn't hallucinate words on 7-segment displays
request.revision = VNRecognizeTextRequestRevision2
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("Handler error: \(error.localizedDescription)\n", stderr)
    exit(1)
}

let ocrResult = OCRResult(
    timestamp: extractedTime,
    timestampSource: timeSource,
    lines: lines,
    observations: observations
)

let encoder = JSONEncoder()
encoder.outputFormatting = .prettyPrinted
if let jsonData = try? encoder.encode(ocrResult),
   let jsonString = String(data: jsonData, encoding: .utf8) {
    print(jsonString)
} else {
    exit(1)
}
