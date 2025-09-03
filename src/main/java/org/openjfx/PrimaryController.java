package org.openjfx;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacv.Java2DFrameUtils;
import static org.bytedeco.opencv.global.opencv_imgcodecs.imread;
import static org.bytedeco.opencv.global.opencv_imgproc.FONT_HERSHEY_SIMPLEX;
import static org.bytedeco.opencv.global.opencv_imgproc.LINE_AA;
import static org.bytedeco.opencv.global.opencv_imgproc.putText;
import static org.bytedeco.opencv.global.opencv_imgproc.rectangle;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;
import static org.bytedeco.opencv.global.opencv_videoio.CAP_PROP_FPS;
import static org.bytedeco.opencv.global.opencv_videoio.CAP_PROP_FRAME_HEIGHT;
import static org.bytedeco.opencv.global.opencv_videoio.CAP_PROP_FRAME_WIDTH;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Point;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_objdetect.FaceDetectorYN;
import org.bytedeco.opencv.opencv_videoio.VideoCapture;
import org.bytedeco.opencv.opencv_videoio.VideoWriter;

import javafx.application.Platform;
import javafx.embed.swing.SwingFXUtils;
import javafx.fxml.FXML;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.stage.FileChooser;


public class PrimaryController {

    // --- UI
    @FXML private ImageView cameraFrame;
    @FXML private ImageView pictureFrame;

    // --- State
    private volatile boolean cameraActive = false;
    private VideoWriter videoWriter;
    private Mat importedImage;
    private volatile Mat currentFrame; 

    // --- Models
    private FaceDetectorYN faceDetector;
    private FaceDetectorYN faceDetectorFast;
    private OpenCVFaceRecognizer recognizer;

    /** Initialize detector + recognizer */
    @FXML
    private void initialize() {
        try {
            var yunetRes = getClass().getResource("/models/face_detection_yunet_2023mar.onnx");
            var sfaceRes = getClass().getResource("/models/face_recognition_sface_2021dec.onnx");
            var trainRes = getClass().getResource("/training");

            if (yunetRes == null || sfaceRes == null) throw new RuntimeException("Models not found in resources!");
            if (trainRes == null) throw new RuntimeException("Training folder not found!");

            String yunetPath = new File(yunetRes.toURI()).getAbsolutePath();
            String sfacePath = new File(sfaceRes.toURI()).getAbsolutePath();
            String trainPath = new File(trainRes.toURI()).getAbsolutePath();

            faceDetector = FaceDetectorYN.create(
                    yunetPath, "", new Size(320, 320),
                    0.9f, 0.3f, 5000,
                    0, 0
            );

            faceDetectorFast = FaceDetectorYN.create(
        yunetPath, "", new Size(320, 320),
        0.9f, 0.3f, 5000,
        0, 0
);

            recognizer = new OpenCVFaceRecognizer(trainPath, sfacePath, yunetPath);

            System.out.println("✅ YuNet + Recognizer initialized");
        } catch (Exception e) {
            System.err.println("⚠️ Initialization failed: " + e.getMessage());
            faceDetector = null;
            recognizer = null;
        }
    }

    /** Start webcam stream */
    @FXML
private void startCamera() {
    if (cameraActive) return;
    cameraActive = true;

    Thread camThread = new Thread(() -> {
        VideoCapture camera = new VideoCapture(0);
       camera.set(CAP_PROP_FRAME_WIDTH, 1280);
camera.set(CAP_PROP_FRAME_HEIGHT, 720);
camera.set(CAP_PROP_FPS, 30);
        Mat frame = new Mat();

        if (camera.isOpened()) {
            int frameW = (int) camera.get(3);
            int frameH = (int) camera.get(4);

            videoWriter = new VideoWriter(
                    "recording.avi",
                    VideoWriter.fourcc((byte) 'M', (byte) 'J', (byte) 'P', (byte) 'G'),
                    30,
                    new Size(frameW, frameH),
                    true
            );

            while (cameraActive && camera.read(frame)) {
                if (!frame.empty() && faceDetector != null && recognizer != null) {
                    currentFrame = frame.clone();  // keep latest snapshot
                    runFastDetection(frame);       // lightweight preview detection
                }

                if (videoWriter.isOpened()) {
                    videoWriter.write(frame);      // write raw frame, not overlayed
                }

                Image fxImage = matToImage(frame);
                Platform.runLater(() -> cameraFrame.setImage(fxImage));
            }
        }

        // cleanup after loop exits
        camera.release();
        if (videoWriter != null) {
            videoWriter.release();
            videoWriter = null;
        }
    });

    camThread.setDaemon(true);
    camThread.start();
}

    @FXML
    private void takeSnapshot() {
        if (currentFrame == null || currentFrame.empty()) return;

        stopCamera();
        Mat snapshot = currentFrame.clone();

        runFaceDetection(snapshot);   // full multi-scale
        Image fxImage = matToImage(snapshot);
        Platform.runLater(() -> cameraFrame.setImage(fxImage));

        System.out.println("📸 Snapshot taken with full recognition");
    }
    @FXML
    private void resumeCamera() {
        if (!cameraActive) startCamera();
    }
    @FXML
private void stopCamera() {
    cameraActive = false;
}

    private void runFastDetection(Mat image) {
        
        faceDetectorFast.setInputSize(new Size(image.cols(), image.rows()));
        
        Mat faces = new Mat();
        faceDetectorFast.detect(image, faces);

        for (int i = 0; i < faces.rows(); i++) {
            FloatPointer fp = new FloatPointer(faces.row(i).data());
            float[] row = new float[faces.cols()];
            fp.get(row);

            int x = Math.round(row[0]);
            int y = Math.round(row[1]);
            int w = Math.round(row[2]);
            int h = Math.round(row[3]);
            float score = row[4];
            if (score < 0.6f) continue;

            String name = recognizer.predictName(image, faces.row(i));

            Scalar color = !"Unknown".equals(name) ? new Scalar(0,255,0,0) : new Scalar(0,0,255,0);
            rectangle(image, new Rect(x, y, w, h), color, 2, LINE_AA, 0);

            drawLabel(image, name, new Point(x, Math.max(20, y - 10)), 0.9, 2);
        }
    }

    /** Import picture */
    @FXML
    private void importPicture() {
        FileChooser fileChooser = new FileChooser();
        fileChooser.setTitle("Import Picture");
        fileChooser.getExtensionFilters().addAll(
                new FileChooser.ExtensionFilter("Image Files", "*.jpg", "*.png", "*.jpeg")
        );

        File file = fileChooser.showOpenDialog(null);
        if (file != null) {
            importedImage = imread(file.getAbsolutePath());
            if (importedImage.empty()) {
                System.err.println("⚠️ Failed to load image: " + file.getAbsolutePath());
                return;
            }

            Image fxImage = matToImage(importedImage);
            pictureFrame.setImage(fxImage);

            System.out.println("✅ Picture imported: " + file.getName());
        }
    }


    /** Scan faces in imported picture */
    @FXML
    public void scanFace() {
        if (importedImage == null || importedImage.empty()) {
            System.err.println("⚠️ No image loaded.");
            return;
        }
        if (faceDetector == null) {
            System.err.println("⚠️ Model not initialized.");
            return;
        }

        runFaceDetection(importedImage);

        Image fxImage = matToImage(importedImage);
        pictureFrame.setImage(fxImage);
    }

    // ---------- Detection Helpers ----------

    private static class Det {
        Rect rect;
        float score;
        String name;
        Point[] landmarks;
        Det(Rect r, float s, String n, Point[] lm) { rect = r; score = s; name = n; landmarks = lm; }
        boolean isKnown() { return name != null && !"Unknown".equals(name); }
    }

    private static double iou(Rect a, Rect b) {
        int x1 = Math.max(a.x(), b.x());
        int y1 = Math.max(a.y(), b.y());
        int x2 = Math.min(a.x() + a.width(),  b.x() + b.width());
        int y2 = Math.min(a.y() + a.height(), b.y() + b.height());
        int w = Math.max(0, x2 - x1);
        int h = Math.max(0, y2 - y1);
        double inter = w * h;
        double uni = (double)a.width() * a.height() + (double)b.width() * b.height() - inter;
        return uni <= 0 ? 0.0 : (inter / uni);
    }

    private List<Det> nmsPreferKnown(List<Det> dets, double iouThresh) {
        List<Det> picked = new ArrayList<>();
        boolean[] suppressed = new boolean[dets.size()];

        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < dets.size(); i++) order.add(i);
        order.sort((i, j) -> Float.compare(dets.get(j).score, dets.get(i).score));

        for (int idx = 0; idx < order.size(); idx++) {
            int i = order.get(idx);
            if (suppressed[i]) continue;

            Det keep = dets.get(i);
            for (int jdx = idx + 1; jdx < order.size(); jdx++) {
                int j = order.get(jdx);
                if (suppressed[j]) continue;

                Det cand = dets.get(j);
                double overlap = iou(keep.rect, cand.rect);
                if (overlap > iouThresh) {
                    if (keep.isKnown() && !cand.isKnown()) {
                        suppressed[j] = true;
                    } else if (!keep.isKnown() && cand.isKnown()) {
                        keep = cand;
                        suppressed[i] = true;
                        i = j;
                    } else {
                        suppressed[j] = true;
                    }
                }
            }
            if (!suppressed[i]) picked.add(keep);
        }
        return picked;
    }

    private void drawLabel(Mat img, String text, Point anchor, double fontScale, int thickness) {
        // Outline first (black), then white
        putText(img, text, anchor, FONT_HERSHEY_SIMPLEX, fontScale,
                new Scalar(0, 0, 0, 0), thickness + 2, LINE_AA, false);
        putText(img, text, anchor, FONT_HERSHEY_SIMPLEX, fontScale,
                new Scalar(255, 255, 255, 0), thickness, LINE_AA, false);
    }

    private void runFaceDetection(Mat image) {
        Mat original = image.clone();
        double[] scales = {2.0, 1.5, 1.0, 0.5};
        List<Det> all = new ArrayList<>();

        for (double scale : scales) {
            Mat scaled = new Mat();
            resize(original, scaled,
                    new Size((int)(original.cols() * scale), (int)(original.rows() * scale)));

            faceDetector.setInputSize(new Size(scaled.cols(), scaled.rows()));
            Mat faces = new Mat();
            faceDetector.detect(scaled, faces);

            for (int i = 0; i < faces.rows(); i++) {
                FloatPointer fp = new FloatPointer(faces.row(i).data());
                float[] row = new float[faces.cols()];
                fp.get(row);

                int x = Math.round(row[0] / (float)scale);
                int y = Math.round(row[1] / (float)scale);
                int w = Math.round(row[2] / (float)scale);
                int h = Math.round(row[3] / (float)scale);
                float score = row[4];
                if (score < 0.6f) continue;

                // Build scaled detection row for recognition
                Mat oneFace = faces.row(i).clone();
                for (int j = 0; j < 15; j++) {
                    oneFace.ptr(0, j).putFloat(row[j] / (float)scale);
                }

                String name = (recognizer != null) ? recognizer.predictName(original, oneFace) : "Unknown";

                // Landmarks
                Point[] lm = new Point[5];
                for (int j = 0; j < 5; j++) {
                    int lx = Math.round(row[5 + j * 2] / (float) scale);
                    int ly = Math.round(row[6 + j * 2] / (float) scale);
                    lm[j] = new Point(lx, ly);
                }

                all.add(new Det(new Rect(x, y, w, h), score, name, lm));
            }
        }

        List<Det> finalDets = nmsPreferKnown(all, 0.5);

        for (Det d : finalDets) {
            Scalar color = d.isKnown() ? new Scalar(0,255,0,0) : new Scalar(0,0,255,0);
            rectangle(image, d.rect, color, 3, LINE_AA, 0);

            String label = d.name + String.format(" (%.2f)", d.score);
            if (!d.name.equals("Unknown")) {
                drawLabel(image, label, new Point(d.rect.x(), Math.max(20, d.rect.y()-10)), 1.0, 2);
            }
            

     
        }
    }

    /** Mat → FX Image */
    private Image matToImage(Mat mat) {
        BufferedImage bImg = Java2DFrameUtils.toBufferedImage(mat);
        return SwingFXUtils.toFXImage(bImg, null);
    }
}
