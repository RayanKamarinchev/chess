import math

import cv2 as cv
import numpy as np


def order_corner_points(corners):
    # Separate corners into individual points
    # Index 0 - top-right
    #       1 - top-left
    #       2 - bottom-left
    #       3 - bottom-right
    corners = [(corner[0][0], corner[0][1]) for corner in corners]
    top_r, top_l, bottom_l, bottom_r = corners[0], corners[1], corners[2], corners[3]
    return (top_l, top_r, bottom_r, bottom_l)


def perspective_transform(image, corners):
    # Order points in clockwise order
    top_l, top_r, bottom_r, bottom_l = corners

    # Determine width of new image which is the max distance between
    # (bottom right and bottom left) or (top right and top left) x-coordinates
    width_A = np.sqrt(((bottom_r[0] - bottom_l[0]) ** 2) + ((bottom_r[1] - bottom_l[1]) ** 2))
    width_B = np.sqrt(((top_r[0] - top_l[0]) ** 2) + ((top_r[1] - top_l[1]) ** 2))
    width = max(int(width_A), int(width_B))

    # Determine height of new image which is the max distance between
    # (top right and bottom right) or (top left and bottom left) y-coordinates
    height_A = np.sqrt(((top_r[0] - bottom_r[0]) ** 2) + ((top_r[1] - bottom_r[1]) ** 2))
    height_B = np.sqrt(((top_l[0] - bottom_l[0]) ** 2) + ((top_l[1] - bottom_l[1]) ** 2))
    height = max(int(height_A), int(height_B))

    # Construct new points to obtain top-down view of image in
    # top_r, top_l, bottom_l, bottom_r order
    dimensions = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                           [0, height - 1]], dtype="float32")

    # Convert to Numpy format
    ordered_corners = np.array(corners, dtype="float32")

    # Find perspective transform matrix
    matrix = cv.getPerspectiveTransform(ordered_corners, dimensions)

    # Return the transformed image
    return cv.warpPerspective(image, matrix, (width, height))




def get_corners(image, grey):
    edges = cv.Canny(grey, 50, 100)
    cv.imshow('gdsgds', edges)
    cv.waitKey(0)
    cv.destroyAllWindows()
    lines = cv.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=100, maxLineGap=20)
    img_lines = image.copy()
    horizontal = []
    vertical = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            a = float((y2-y1)/(x2-x1+0.1))
            if math.tan(math.pi/6) > a > math.tan(-math.pi/6):
                start_point = y1+a*(w/2-x1)
                horizontal.append((a, start_point))
                cv.line(img_lines, (x1, y1), (x2, y2), (0, 0, 255), 20)

    for line in horizontal:
        cv.line(img_lines, (0, int(line[1]-line[0]*(w/2))), (w-1, int(line[1]+line[0]*(w/2-1))), (0, 255, 0), 2)

    img_lines = cv.resize(img_lines, (image.shape[1] // 2, image.shape[0] // 2))
    cv.imshow('gdsgds', img_lines)
    cv.waitKey(0)
    cv.destroyAllWindows()

    return img_lines


CHESSBOARD_FILE_PATH = 'imgs/chessboard_unordered.jpg'
# CHESSBOARD_FILE_PATH = 'top_imgs/img4.jpg'
PADDING = (15, 20)
NEED_ROTATE = True
NEED_PADDING = True
OUTPUT_IMAGE_SIZE = (500, 500)

image = cv.imread(CHESSBOARD_FILE_PATH)

# fix distortion
mtx = np.array([[1.18832300e+03, 0, 7.56006360e+02],
                [0, 1.18958114e+03, 4.98693252e+02],
                [0, 0, 1]])
dist = np.array([[-0.45378038, 0.33037059, 0.0040213, 0.00689825, -0.16291342]])
h, w = 1200, 1600
newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

# dst = cv.undistort(image, mtx, dist, None, newcameramtx)
# x, y, w, h = roi
# image = dst[y:y + h, x:x + w]

gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
smooth = cv.GaussianBlur(gray, (9, 9), 0)

get_corners(image, smooth)

# # find biggest square area
# cnts = cv.findContours(thresh.copy(), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
# cnts = imutils.grab_contours(cnts)
# cnts = sorted(cnts, key=cv.contourArea, reverse = True)
#
# peri = cv.arcLength(cnts[0], True)
# biggest_cnt = cv.approxPolyDP(cnts[0], 0.025 * peri, True)
#
# imagedrawed = image.copy()
# imagedrawed = cv.drawContours(imagedrawed, [biggest_cnt], -1, (255,0,0), 5)
#
# main_corners = order_corner_points(biggest_cnt)
#
# transformed = perspective_transform(image.copy(), main_corners)
# # cv2.imwrite('transformed.jpg', transformed)


# SQUARE_SIZE = 3*8  # in cm (or any consistent unit)
#
# # Prepare object points: (0,0,0), (1,0,0), ..., (8,5,0) * square size
# # objp = np.zeros((, 3), np.float32)
# # objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
# objp = np.array([[0, 0, 0],
#                  [1, 0, 0],
#                  [1, 1, 0],
#                  [0, 1, 0]], dtype=np.float32)
# objp *= SQUARE_SIZE
# main_corners = np.array(main_corners).astype(np.float32).reshape(-1, 1, 2)
#
# criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# corners_refined = cv.cornerSubPix(gray, main_corners, (11, 11), (-1, -1), criteria)
#
# # Solve for rotation and translation vectors
# ret, rvec, tvec = cv.solvePnP(objp, corners_refined, mtx, dist)
#
# if ret:
#     print("rvec (rotation vector):\n", rvec)
#     print("tvec (translation vector):\n", tvec)
#     print(corners_refined)
# else:
#     print("solvePnP failed to find a solution.")
#
# # dist_coeffs = np.zeros((5, 1))
# #
# # # Draw axis on image
# # axis_length = 3  # mm
# # axis = np.float32([[axis_length, 0, 0],   # X - red
# #                    [0, axis_length, 0],   # Y - green
# #                    [0, 0, -axis_length]]) # Z - blue (into the board)
# #
# # imgpts, _ = cv2.projectPoints(axis, rvec, tvec, camera_matrix, dist_coeffs)
# # corner = tuple(corners_refined[0].ravel().astype(int))
# # image = cv2.line(image, corner, tuple(imgpts[0].ravel().astype(int)), (0, 0, 255), 3)  # X - red
# # image = cv2.line(image, corner, tuple(imgpts[1].ravel().astype(int)), (0, 255, 0), 3)  # Y - green
# # image = cv2.line(image, corner, tuple(imgpts[2].ravel().astype(int)), (255, 0, 0), 3)  # Z - blue
# # for corner in corners_refined:
# #     x, y = corner.ravel()
# #     cv2.circle(image, (int(x), int(y)), 5, (0, 0, 255), -1)  # Red circles for refined corners
# #
# # # Display the image with detected and refined corners
# # cv2.imshow('Corners Visualization', image)
# # cv2.waitKey(0)
# # cv2.destroyAllWindows()
#
# # Measured real-world position of a point on the checkerboard (e.g., bottom-left corner)
# world_point_pose = np.array([0, 0, 0])  # in meters
#
# # Scale to mm for consistent units with tvecs
# world_point_pose_mm = world_point_pose * 1000
#
# # === Helper: Convert rvec, tvec to 4x4 transformation matrix ===
# def matrix_from_vecs(tvec, rvec):
#     R, _ = cv.Rodrigues(rvec)
#     T = np.eye(4)
#     T[:3, :3] = R
#     T[:3, 3] = tvec.flatten()
#     return T
#
# # === Step 1: Pose of board in camera frame ===
# board_pose_in_camera_frame = matrix_from_vecs(tvec, rvec)
#
# # === Step 2: Pose of camera in board frame ===
# pose_of_camera_in_board_frame = np.linalg.inv(board_pose_in_camera_frame)
#
# # === Step 3: Transform from board to world ===
# # Assuming world and board frames are aligned (i.e., no rotation), just translation
# transform_from_board_to_world = np.eye(4)
# transform_from_board_to_world[:3, 3] = world_point_pose_mm
#
# # === Step 4: Camera pose in world frame ===
# camera_in_world = np.dot(transform_from_board_to_world, pose_of_camera_in_board_frame)
#
# # === Result ===
# print("Camera position in world frame (mm):", camera_in_world[:3, 3])
