#if os(iOS)
import PhotosUI
import SwiftUI
import UIKit

/// Save a photo from the library as a JPEG in the temporary directory,
/// at most 2048 pixels on the longer side, and return its path. `nil`
/// when the photo cannot be loaded or decoded.
func savePickedPhoto(_ item: PhotosPickerItem) async -> String? {
    guard let data = try? await item.loadTransferable(type: Data.self) else { return nil }
    return await Task.detached(priority: .userInitiated) { () -> String? in
        guard let image = UIImage(data: data) else { return nil }
        let longer = max(image.size.width, image.size.height)
        let scale = longer > 2048 ? 2048 / longer : 1
        let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let resized = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        guard let jpeg = resized.jpegData(compressionQuality: 0.85) else { return nil }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("photo-\(UUID().uuidString.prefix(8)).jpg")
        do {
            try jpeg.write(to: url)
            return url.path
        } catch {
            return nil
        }
    }.value
}
#endif
