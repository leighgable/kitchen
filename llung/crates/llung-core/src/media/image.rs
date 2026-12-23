// llung-core/src/media/image.rs
//
// Lightweight attachment transfer: the `/llung/img/1.0.0`
// request-response protocol shared by every node and the relay. It
// carries PEER AVATARS, MESSAGE IMAGES and MESSAGE DOCUMENTS (text
// files and PDFs):
//
// - Blobs are bounded: MAX_IMAGE_BYTES (8 MiB) for images,
//   MAX_DOCUMENT_BYTES (32 MiB) for documents. Anything bigger travels
//   by other means; the relay is a small VPS, not a CDN. Model
//   attachments keep the smaller MAX_MODEL_IMAGE_BYTES cap (vision APIs
//   reject big data URLs).
// - Puts are validated (`validate_put`: kind, size cap, content matches
//   the kind, sha256(cid) == data) on BOTH sides, so a junk-spewing
//   peer can't fill the store.
// - `Put` is an upload to whoever serves it (relay cache, or a peer that
//   asked); `Get` fetches by content id.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// libp2p stream protocol for image and document transfer.
pub const IMAGE_PROTOCOL: &str = "/llung/img/1.0.0";
/// Hard cap per transferred image (attachments + avatars). Shared by
/// every node AND the relay — both sides validate against it, so it
/// can only change with a coordinated rebuild.
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// Hard cap per transferred document. Shared by every node AND the
/// relay, like [`MAX_IMAGE_BYTES`].
pub const MAX_DOCUMENT_BYTES: usize = 32 * 1024 * 1024;
/// What a model backend accepts as an inline image attachment. Kept
/// separate from the transfer cap: Anthropic et al. reject multi-MB
/// base64 data URLs even though the p2p transfer carries them fine.
pub const MAX_MODEL_IMAGE_BYTES: usize = 512 * 1024;
/// Codec bound for the protocol: the largest payload as CBOR encodes
/// it (an array of integers, up to two bytes per payload byte) +
/// cid/mime headroom. Explicit on BOTH sides — the cbor defaults (1 MiB
/// req / 10 MiB resp) would silently cut larger puts.
pub const IMAGE_WIRE_MAX: u64 = 2 * MAX_DOCUMENT_BYTES as u64 + 64 * 1024;

/// How long one Put or Get may take, request and response together.
/// Every node AND the relay configure the protocol with it. A document
/// at the cap is 64 MiB on the wire: that fits at about 4.3 Mbit/s.
pub const IMAGE_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The cbor codec every image behaviour (client AND relay) must use,
/// so request/response size limits match the validated payload cap.
pub fn image_codec()
-> libp2p::request_response::cbor::codec::Codec<ImageRequest, ImageResponse> {
    libp2p::request_response::cbor::codec::Codec::default()
        .set_request_size_maximum(IMAGE_WIRE_MAX)
        .set_response_size_maximum(IMAGE_WIRE_MAX)
}
/// identify agent_version a relay server advertises; clients use it to
/// pick whom to cache images on / fetch images from.
pub const RELAY_AGENT_VERSION: &str = "/llung/relay/1.0.0";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageRequest {
    /// Upload an image or a document into the peer's/relay's cache.
    Put {
        cid: String,
        mime_type: String,
        data: Vec<u8>,
    },
    /// Fetch a cached image or document by content id.
    Get { cid: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageResponse {
    PutAck { accepted: bool, reason: Option<String> },
    Got { mime_type: String, data: Vec<u8> },
    NotFound,
}

/// The sha256 hex digest of `data`.
pub fn image_cid(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Whether `cid` is a content id of `data`: its sha256 hex digest
/// ([`image_cid`]) or the CIDv1 string
/// [`crate::utils::generate_cid_from_bytes`] gives, which is what
/// avatars and message attachments are named by.
pub fn cid_matches(cid: &str, data: &[u8]) -> bool {
    image_cid(data) == cid || crate::utils::generate_cid_from_bytes(data).is_ok_and(|v1| v1 == cid)
}

/// What the protocol carries, by mime type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlobKind {
    /// `image/*`.
    Image,
    /// `text/*` and `application/json`.
    Text,
    /// `application/pdf`.
    Pdf,
}

impl BlobKind {
    /// The kind of `mime_type` (parameters such as `; charset=utf-8`
    /// are ignored); `None` for a type the protocol does not carry.
    pub fn of(mime_type: &str) -> Option<Self> {
        let essence = mime_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        if essence.starts_with("image/") {
            Some(Self::Image)
        } else if essence.starts_with("text/") || essence == "application/json" {
            Some(Self::Text)
        } else if essence == "application/pdf" {
            Some(Self::Pdf)
        } else {
            None
        }
    }

    /// The size cap of this kind.
    pub fn max_bytes(self) -> usize {
        match self {
            Self::Image => MAX_IMAGE_BYTES,
            Self::Text | Self::Pdf => MAX_DOCUMENT_BYTES,
        }
    }
}

/// Validation every receiver applies before storing or acking a Put:
/// the mime type is one the protocol carries, the data is not empty and
/// within its kind's size cap, text is UTF-8 without NUL bytes, a PDF
/// has its `%PDF-` marker in the first KiB, and `cid` is a content id
/// of the data ([`cid_matches`]). Returns the rejection reason, if
/// invalid.
pub fn validate_put(cid: &str, mime_type: &str, data: &[u8]) -> Result<(), String> {
    let kind = BlobKind::of(mime_type)
        .ok_or_else(|| format!("not an image, text or PDF mime: {mime_type}"))?;
    if data.is_empty() {
        return Err("empty attachment".into());
    }
    if data.len() > kind.max_bytes() {
        return Err(format!("{} bytes exceeds the {}-byte cap", data.len(), kind.max_bytes()));
    }
    match kind {
        BlobKind::Image => {}
        BlobKind::Text => {
            if std::str::from_utf8(data).is_err() || data.contains(&0) {
                return Err(format!("{mime_type} data is not UTF-8 text"));
            }
        }
        BlobKind::Pdf => {
            let head = &data[..data.len().min(1024)];
            if !head.windows(5).any(|w| w == b"%PDF-") {
                return Err("application/pdf data has no %PDF- marker".into());
            }
        }
    }
    if !cid_matches(cid, data) {
        return Err("cid does not match the data".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_good_puts() {
        let data = b"fake-png-bytes";
        let cid = image_cid(data);
        assert!(validate_put(&cid, "image/png", data).is_ok());

        let text = "notes: caf\u{e9}\n".as_bytes();
        for mime in ["text/plain", "text/markdown; charset=utf-8", "text/x-rust", "application/json"] {
            assert!(validate_put(&image_cid(text), mime, text).is_ok(), "{mime}");
        }
        let pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj";
        assert!(validate_put(&image_cid(pdf), "application/pdf", pdf).is_ok());
        // Some PDFs carry a preamble before the marker.
        let mut late = vec![b'\n'; 200];
        late.extend_from_slice(pdf);
        assert!(validate_put(&image_cid(&late), "Application/PDF", &late).is_ok());
    }

    #[test]
    fn both_content_id_forms_are_accepted() {
        let data = b"fake-png-bytes";
        let v1 = crate::utils::generate_cid_from_bytes(data).unwrap();
        assert_ne!(v1, image_cid(data));
        assert!(validate_put(&v1, "image/png", data).is_ok());
        assert!(validate_put(&image_cid(data), "image/png", data).is_ok());
        // The id of other data, in either form, is refused.
        let other = crate::utils::generate_cid_from_bytes(b"other").unwrap();
        assert!(validate_put(&other, "image/png", data).is_err());
        assert!(validate_put(&image_cid(b"other"), "image/png", data).is_err());
    }

    #[test]
    fn validate_rejects_junk() {
        let data = b"fake-png-bytes";
        let cid = image_cid(data);
        assert!(validate_put("deadbeef", "image/png", data).is_err());
        assert!(validate_put(&cid, "image/png", &[]).is_err());
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        assert!(validate_put(&image_cid(&big), "image/png", &big).is_err());
        // Types the protocol does not carry.
        for mime in ["application/zip", "application/octet-stream", "audio/mpeg", ""] {
            assert!(validate_put(&cid, mime, data).is_err(), "{mime}");
        }
    }

    #[test]
    fn documents_must_be_what_their_mime_says() {
        let binary = [0x89u8, b'P', b'N', b'G', 0xff, 0x00];
        assert!(validate_put(&image_cid(&binary), "text/plain", &binary).unwrap_err().contains("UTF-8"));
        let nul = b"looks like text\0but is not";
        assert!(validate_put(&image_cid(nul), "text/plain", nul).is_err());
        let not_pdf = b"just some text";
        assert!(validate_put(&image_cid(not_pdf), "application/pdf", not_pdf).unwrap_err().contains("%PDF-"));
    }

    #[test]
    fn each_kind_has_its_own_size_cap() {
        // Over the image cap, within the document cap.
        let text = vec![b'a'; MAX_IMAGE_BYTES + 1];
        assert!(validate_put(&image_cid(&text), "text/plain", &text).is_ok());
        assert!(validate_put(&image_cid(&text), "image/png", &text).is_err());
        let huge = vec![b'a'; MAX_DOCUMENT_BYTES + 1];
        assert!(validate_put(&image_cid(&huge), "text/plain", &huge).is_err());
        assert_eq!(BlobKind::of("image/jpeg").map(BlobKind::max_bytes), Some(MAX_IMAGE_BYTES));
        assert_eq!(BlobKind::of("application/pdf").map(BlobKind::max_bytes), Some(MAX_DOCUMENT_BYTES));
        assert!(IMAGE_WIRE_MAX > 2 * MAX_DOCUMENT_BYTES as u64);
    }

    #[test]
    fn request_response_round_trip_through_cbor_shape() {
        let req = ImageRequest::Put {
            cid: "abc".into(),
            mime_type: "image/png".into(),
            data: vec![1, 2, 3],
        };
        let json = serde_json::to_value(&req).unwrap();
        let back: ImageRequest = serde_json::from_value(json).unwrap();
        assert_eq!(req, back);
        let resp = ImageResponse::NotFound;
        let back: ImageResponse =
            serde_json::from_value(serde_json::to_value(&resp).unwrap()).unwrap();
        assert_eq!(resp, back);
    }
}
