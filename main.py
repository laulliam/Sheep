#!/usr/bin/env python3
"""
羊了个羊图像识别辅助脚本
通过截图自动分析并推荐最佳点击位置
"""

import cv2
import numpy as np
# import pytesseract
import Quartz
import mss
from PIL import Image, ImageGrab, ImageOps
import time
import json
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt

class YangImageAnalyzer:
    """羊了个羊图像分析器"""
    
    def __init__(self):
        pass

    def get_wechat_sheep_window(self):
        """使用 macOS Quartz 接口精确获取‘羊了个羊’窗口位置"""
        window_list = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
        
        for win in window_list:
            name = win.get('kCGWindowName', '')
            owner = win.get('kCGWindowOwnerName', '')
            if name == '羊了个羊：星球' or (owner == '微信' and name == ''):
                bounds = win.get('kCGWindowBounds')
                return {
                    "top": int(bounds['Y']),
                    "left": int(bounds['X']),
                    "width": int(bounds['Width']),
                    "height": int(bounds['Height'])
                }
        return None
    
        
    def capture_screen(self):
        """捕获屏幕区域"""
        region = self.get_wechat_sheep_window()

        with mss.mss() as sct:
            screenshot = np.array(sct.grab(region))
            screenshot = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
            return screenshot

    def match_all_blocks(self, original, threshold=0.4):
        all_matches = []  # 存储所有匹配结果（模板名+位置）
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)  # 转为灰度图提高匹配效率
        for i in range(9, 10):
            # 读取模板（灰度）
            template_path = f'./items/block_{i+1}_.png'
            ## fix: libpng warnning
            # img = Image.open(template_path)
            # img.save(template_path, icc_profile=None) 
            template = cv2.imread(template_path)
            template = cv2.resize(template, (40, 40))
            # template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)  # 转为灰度图提高匹配效率
            w, h, _ = template.shape  # 获取模板宽高
            # 模板匹配（用归一化相关系数，匹配度越接近1越好）
            res = cv2.matchTemplate(original, template, cv2.TM_CCOEFF_NORMED)
            
            # 筛选所有超过阈值的匹配位置
            loc = np.where(res >= threshold)
            
            # 记录当前模板的所有匹配框
            for pt in zip(*loc[::-1]):  # 转换坐标顺序（x,y）
                all_matches.append({
                    "template": template_path.split("/")[-1],  # 模板名称
                    "box": (pt[0], pt[1], w, h)  # 匹配框（x,y,宽,高）
                })
        
        # 非极大值抑制（NMS）：去除重叠的重复框
        def non_max_suppression(boxes, overlapThresh=0.3):
            if len(boxes) == 0:
                return []
            boxes = np.array([b["box"] for b in boxes])
            pick = []
            x1 = boxes[:, 0]
            y1 = boxes[:, 1]
            x2 = boxes[:, 0] + boxes[:, 2]
            y2 = boxes[:, 1] + boxes[:, 3]
            area = (x2 - x1 + 1) * (y2 - y1 + 1)
            idxs = np.argsort(y2)
            while len(idxs) > 0:
                last = len(idxs) - 1
                i = idxs[last]
                pick.append(i)
                xx1 = np.maximum(x1[i], x1[idxs[:last]])
                yy1 = np.maximum(y1[i], y1[idxs[:last]])
                xx2 = np.minimum(x2[i], x2[idxs[:last]])
                yy2 = np.minimum(y2[i], y2[idxs[:last]])
                w = np.maximum(0, xx2 - xx1 + 1)
                h = np.maximum(0, yy2 - yy1 + 1)
                overlap = (w * h) / area[idxs[:last]]
                idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
            return [all_matches[i] for i in pick]
        
        # 去重后结果
        final_matches = non_max_suppression(all_matches)
        
        # 在原图上绘制所有匹配框
        for match in final_matches:
            x, y, w, h = match["box"]
            cv2.rectangle(original, (x, y), (x + w, y + h), (0, 0, 255), 2)
     
        cv2.imshow('test', original)
        cv2.waitKey(0)

        return original, final_matches


        def preprocess_image(self, image):
            """图像预处理"""
            # 转换为灰度图
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # 高斯模糊去噪
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # 边缘检测
            edges = cv2.Canny(blurred, 50, 150)
            
            # 膨胀操作增强边缘
            # kernel = np.ones((3, 3), np.uint8)
            # dilated = cv2.dilate(edges, kernel, iterations=1)
            
            return edges, gray
        
        def detect_grid_cells(self, image, edges):
            """检测棋盘格子"""
            # 寻找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            cells = []
            min_area = 500  # 最小格子面积
            max_area = 5000  # 最大格子面积
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if min_area < area < max_area:
                    # 获取边界矩形
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # 计算中心点
                    center_x = x + w // 2
                    center_y = y + h // 2
                    
                    # 确保宽高比接近正方形
                    aspect_ratio = w / h
                    if 0.8 < aspect_ratio < 1.2:
                        cells.append({
                            'x': x,
                            'y': y,
                            'width': w,
                            'height': h,
                            'center': (center_x, center_y),
                            'area': area,
                            'contour': contour
                        })
            
            # 按位置排序（从上到下，从左到右）
            cells.sort(key=lambda c: (c['y'] // 50, c['x']))
            
            return cells
        
        def extract_item_from_cell(self, image, cell):
            """从格子中提取道具图像"""
            x, y, w, h = cell['x'], cell['y'], cell['width'], cell['height']
            
            # 提取格子区域，稍微缩小以避免边缘
            padding = 5
            cell_img = image[y+padding:y+h-padding, x+padding:x+w-padding]
            
            return cell_img
        
        def recognize_item_type(self, cell_image):
            """识别道具类型"""
            # 方法1: 颜色直方图匹配
            color_features = self.extract_color_features(cell_image)
            
            # 方法2: 形状匹配（如果使用模板）
            shape_type = self.match_shape(cell_image)
            
            # 方法3: 使用OCR识别文字（某些道具上有文字）
            # text_type = self.recognize_text(cell_image)
            
            # 综合判断道具类型
            item_type = self.combine_recognitions(color_features, shape_type)
            
            return item_type
        
        def extract_color_features(self, image):
            """提取颜色特征"""
            # 转换到HSV空间
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # 计算主要颜色
            pixels = image.reshape(-1, 3)
            color_counts = Counter(map(tuple, pixels))
            
            # 获取最常见的颜色
            dominant_color = color_counts.most_common(1)[0][0]
            
            return dominant_color
        
        def match_shape(self, image):
            """形状匹配（需要提前准备模板）"""
            # 这里可以使用模板匹配或特征匹配
            # 由于道具形状多样，可以准备模板图像
            
            templates_dir = Path("templates")
            if templates_dir.exists():
                best_match = None
                best_score = 0
                
                for template_file in templates_dir.glob("*.png"):
                    template = cv2.imread(str(template_file))
                    
                    # 调整模板大小
                    template_resized = cv2.resize(template, (image.shape[1], image.shape[0]))
                    
                    # 模板匹配
                    result = cv2.matchTemplate(image, template_resized, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    
                    if max_val > best_score and max_val > self.match_threshold:
                        best_score = max_val
                        best_match = template_file.stem
                
                return best_match
            
            return None
        
        # def recognize_text(self, image):
        #     """使用OCR识别文字"""
        #     # 转换为灰度图
        #     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
        #     # 二值化
        #     _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
            
        #     # 使用pytesseract识别
        #     text = pytesseract.image_to_string(binary, config='--psm 10')
            
        #     return text.strip()
        
        def combine_recognitions(self, color, shape):
            """综合判断道具类型"""
            # 简单的规则匹配
            # 实际应用中可以使用机器学习模型
            
            item_map = {
                'green': 1,    # 草
                'orange': 2,   # 胡萝卜
                'blue': 3,     # 手套
                'purple': 4,   # 瓶子
                'brown': 5,    # 刷子
                'cyan': 6,     # 剪刀
                'yellow': 7,   # 铃铛
                'red': 8,      # 球
            }
            
            # 根据颜色判断
            r, g, b = color[:3]
            
            if g > 150 and r < 100 and b < 100:
                return item_map['green']
            elif r > 200 and g > 100 and b < 50:
                return item_map['orange']
            elif b > 150 and r < 100:
                return item_map['blue']
            elif r > 150 and b > 150 and g < 100:
                return item_map['purple']
            elif r > 100 and g > 50 and b > 50:
                return item_map['brown']
            elif g > 150 and b > 150:
                return item_map['cyan']
            elif r > 200 and g > 150 and b < 100:
                return item_map['yellow']
            elif r > 200 and g < 100 and b < 100:
                return item_map['red']
            
            return 0  # 未知
        
        def analyze_board(self, image):
            """从图像分析棋盘状态"""
            # 预处理
            edges, gray = self.preprocess_image(image)
            
            # 检测格子
            cells = self.detect_grid_cells(image, edges)
            
            return 
            # 识别每个格子的道具
            board_state = []
            for i, cell in enumerate(cells):
                cell_img = self.extract_item_from_cell(image, cell)
                item_type = self.recognize_item_type(cell_img)
                
                board_state.append({
                    'id': i,
                    'type': item_type,
                    'position': cell['center'],
                    'bbox': (cell['x'], cell['y'], cell['width'], cell['height'])
                })
            
            return board_state, image, cells
        

        def visualize_analysis(self, image, board_state, cells, output_path=None):
            """可视化分析结果"""
            result_img = image.copy()
            
            # 绘制格子
            for cell in cells:
                x, y, w, h = cell['x'], cell['y'], cell['width'], cell['height']
                cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 绘制道具类型和推荐标记
            for item in board_state:
                x, y = item['position']
                item_type = item['type']
                
                # 绘制道具编号
                cv2.putText(result_img, str(item_type), (x-10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 如果有推荐标记，绘制高亮框
                if item.get('recommended', False):
                    bx, by, bw, bh = item['bbox']
                    cv2.rectangle(result_img, (bx, by), (bx+bw, by+bh), (0, 0, 255), 3)
            
            if output_path:
                cv2.imwrite(output_path, result_img)
            
            return result_img

class YangStrategyAdvisor:
    """羊了个羊策略建议器"""
    
    def __init__(self):
        self.slot_capacity = 7
        self.recent_moves = []
        
    def recommend_moves(self, board_state):
        """推荐最佳移动"""
        # 统计道具数量
        type_counts = Counter([item['type'] for item in board_state])
        
        # 找出数量最多的道具类型（优先消除）
        most_common = type_counts.most_common()
        
        recommendations = []
        
        for item_type, count in most_common:
            if count >= 2:  # 至少有2个相同道具才推荐
                # 找到该类型的所有道具
                items_of_type = [item for item in board_state if item['type'] == item_type]
                
                # 计算每个道具的"紧迫度"
                for item in items_of_type:
                    # 简单的紧迫度计算：类型越少见越紧迫
                    urgency = 10 - count
                    
                    # 考虑位置（顶部道具更优先）
                    x, y = item['position']
                    position_score = y / 1000  # 越低越优先
                    
                    total_score = urgency * 0.7 + position_score * 0.3
                    
                    recommendations.append({
                        'item': item,
                        'type': item_type,
                        'count': count,
                        'score': total_score,
                        'reason': f"类型{item_type}有{count}个，建议优先消除"
                    })
        
        # 按分数排序
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        # 标记前3个推荐的道具
        for i, rec in enumerate(recommendations[:3]):
            rec['item']['recommended'] = True
            rec['priority'] = i + 1
        
        return recommendations[:5]  # 返回前5个推荐
    
    def analyze_difficulty(self, board_state):
        """分析当前难度"""
        total_items = len(board_state)
        unique_types = len(set([item['type'] for item in board_state]))
        
        if unique_types > 10 and total_items > 20:
            difficulty = "困难"
            advice = "道具种类过多，建议谨慎选择，优先消除数量多的类型"
        elif unique_types > 7:
            difficulty = "中等"
            advice = "保持槽位空间，注意道具分布"
        else:
            difficulty = "简单"
            advice = "可以按顺序消除，注意规划"
        
        return {
            'difficulty': difficulty,
            'total_items': total_items,
            'unique_types': unique_types,
            'advice': advice
        }

def main():
    """主函数"""
    print("=" * 60)
    print("《羊了个羊》图像识别辅助工具")
    print("=" * 60)
    
    analyzer = YangImageAnalyzer()
    # advisor = YangStrategyAdvisor()
    # image = analyzer.capture_screen()
    image = cv2.imread('demo.png', cv2.COLOR_BGRA2BGR)
    analyzer.match_all_blocks(image)
    # 

    # dilated, gray = analyzer.preprocess_image(image)
    # cv2.imshow('Canny Edges', dilated)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # analyzer.analyze_board(image)

    # print(f"检测到 {len(board_state)} 个道具")
    
    # # 显示分析结果
    # for item in board_state[:10]:  # 只显示前10个
    #     print(f"道具{item['id']}: 类型{item['type']} 位置{item['position']}")
    
    # # 推荐操作
    # recommendations = advisor.recommend_moves(board_state)
    # print("\n推荐操作:")
    # for rec in recommendations[:3]:
    #     print(f"- {rec['reason']}")
    
    # # 保存可视化结果
    # result_img = analyzer.visualize_analysis(image, board_state, cells, "analysis_result.png")
    # print("\n分析结果已保存到 analysis_result.png")
        
  
            

if __name__ == "__main__":  
    main()