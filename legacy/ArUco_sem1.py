import cv2
import numpy as np
import cv2.aruco as aruco

def Aruco_augmented_reality(img_path, poster_path, scale=5.0, off_x=0.0, off_y=0.0):
    # 1. Load Images
    frame = cv2.imread(img_path)
    poster = cv2.imread(poster_path)

    if frame is None or poster is None:
        print("Error: Images not found.")
        return

    h_p, w_p = poster.shape[:2]

    # 2. Define the "Virtual Source" points with Offset
    # Center of the poster
    center_w = w_p/2
    center_h = h_p/2

    # Size of the 'marker window' on the poster
    marker_w = w_p/scale
    marker_h = h_p/scale

    # Apply Offset: Moving the marker window on the source image
    # shifts the poster in the opposite direction on the wall.
    # We multiply by window size so an offset of 1.0 = 1 marker width.
    adj_center_w = center_w - (off_x * marker_w)
    adj_center_h = center_h - (off_y * marker_h)

    # 4 corners on the poster that will match the ArUco marker
    src_pts = np.float32([
        [adj_center_w - marker_w / 2, adj_center_h - marker_h / 2],  # TL
        [adj_center_w + marker_w / 2, adj_center_h - marker_h / 2],  # TR
        [adj_center_w + marker_w / 2, adj_center_h + marker_h / 2],  # BR
        [adj_center_w - marker_w / 2, adj_center_h + marker_h / 2]   # BL
    ])

    # 3. ArUco Detection
    aruco_dict = aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    detector = aruco.ArucoDetector(aruco_dict)
    corners, ids, _ = detector.detectMarkers(frame)

    if ids is not None:
        result = frame.copy()
        for i in range(len(ids)):
            dst_pts = corners[i][0].astype(np.float32)

            # 4. Homography Calculation
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)

            # 5. Warp Entire Poster
            warped_poster = cv2.warpPerspective(poster, M, (frame.shape[1], frame.shape[0]))

            # 6. Precise Masking for the full poster area
            full_poster_corners = np.float32([[0, 0], [w_p, 0], [w_p, h_p], [0, h_p]])
            projected_full_corners = cv2.perspectiveTransform(full_poster_corners.reshape(-1, 1, 2), M)
            projected_full_corners = projected_full_corners.reshape(4, 2)

            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, projected_full_corners.astype(np.int32), 255)

            # 7. Blend
            mask_inv = cv2.bitwise_not(mask)
            bg = cv2.bitwise_and(result, result, mask=mask_inv)
            fg = cv2.bitwise_and(warped_poster, warped_poster, mask=mask)
            result = cv2.add(bg, fg)

        # 8. Display 800x800
        cv2.namedWindow("Augmented Wall Poster", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Augmented Wall Poster", 800, 800)
        cv2.imshow("Augmented Wall Poster", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No ArUco marker detected.")


if __name__ == "__main__":
    Aruco_augmented_reality(
        "20221115_113437.jpg",
        "Porsche1.jpg",
        scale=5.0,
        off_x=0.0,
        off_y=0.0
    )