# main.py
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles  # 确保导入StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import HTTPException
import json
import os
import sys
import asyncio
from pathlib import Path
from typing import Optional
import uuid
import json

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 导入可能用到的自定义模块
try:
    from model_3d_generator import generate_chemical_structure, create_3d_model_file, process_general_3d_request
except ImportError:
    # 处理模块不存在的情况
    pass

# 1. 创建FastAPI应用实例
app = FastAPI(title="AI 3D Generator API", version="0.1.0")

# 2. 配置静态文件服务 - 这是关键部分！
# 这行代码应该放在这里，在定义任何路由之前
app.mount("/static", StaticFiles(directory="static"), name="static")

# 3. 配置模板
templates = Jinja2Templates(directory="templates")

# 全局变量和配置
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("3d_assets")
OUTPUT_DIR.mkdir(exist_ok=True)

# 4. 定义路由和处理程序
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """渲染主页面"""
    return templates.TemplateResponse("index.html", {"request": request})

# 在 main.py 中更新 generate_3d 端点
@app.post("/api/generate_3d")
async def generate_3d(
    request: Request,
    request_type: str = Form(...), 
    input_text: str = Form(...),
    chemical_input: Optional[str] = Form(None)
):
    """API端点：接收生成请求并返回3D模型结果"""
    try:
        # 打印接收到的表单数据
        form_data = await request.form()
        print(f"接收到的表单数据: {dict(form_data)}")
        
        model_id = str(uuid.uuid4())
        output_path = OUTPUT_DIR / f"{model_id}.obj"
        
        print(f"处理请求 - 类型: {request_type}, 输入: {input_text}, 化学输入: {chemical_input}")
        print(f"模型ID: {model_id}, 输出路径: {output_path}")
        
        if request_type == "chemical":
            # 处理化学结构请求
            chemical_input_to_use = chemical_input if chemical_input else input_text
            print(f"处理化学结构: {chemical_input_to_use}")
            
            chemical_data, error = generate_chemical_structure(chemical_input_to_use)
            
            if error:
                print(f"化学结构生成错误: {error}")
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": error, "input": chemical_input_to_use}
                )
            
            print(f"化学数据生成成功，原子数: {len(chemical_data['atoms'])}, 键数: {len(chemical_data['bonds'])}")
            
            # 创建3D模型文件
            success, error_msg = create_3d_model_file(chemical_data, output_path)
            
            if not success:
                print(f"创建3D模型文件错误: {error_msg}")
                return JSONResponse(
                    status_code=500,
                    content={"status": "error", "message": error_msg}
                )
            
            response_data = {
                "status": "success",
                "message": "化学结构生成成功",
                "model_id": model_id,
                "model_url": f"/api/get_model/{model_id}",
                "chemical_data": chemical_data
            }
            
            print(f"请求处理成功，响应: {response_data}")
            return JSONResponse(content=response_data)
            
        else:
            # 处理通用3D请求
            print(f"处理通用3D请求: {input_text}")
            
            # 这里可以调用 process_general_3d_request 或其它通用3D生成函数
            result = process_general_3d_request(input_text)
            
            # 创建更复杂的测试模型，而不是简单的立方体
            try:
                import trimesh
                # 创建多个几何体组成的复杂模型
                box = trimesh.creation.box([1, 1, 1])
                sphere = trimesh.creation.icosphere(radius=0.5)
                sphere.apply_translation([1.5, 0, 0])
                
                # 合并几何体
                mesh = trimesh.util.concatenate([box, sphere])
                mesh.export(output_path)
                
                print(f"通用3D模型已保存: {output_path}")
                
                # 创建基本元数据文件
                metadata = {
                    "atoms": [],
                    "bonds": [],
                    "formula": "N/A",
                    "molecular_weight": 0,
                    "smiles": "N/A",
                    "type": "general",
                    "description": input_text
                }
                
                metadata_path = output_path.with_suffix('.json')
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                print(f"通用模型元数据已保存: {metadata_path}")
                
            except Exception as e:
                print(f"创建通用模型时出错: {str(e)}")
                # 回退到简单立方体
                import trimesh
                cube = trimesh.creation.box([1, 1, 1])
                cube.export(output_path)
                print(f"使用回退方案创建通用模型: {output_path}")
            
            result.update({
                "model_id": model_id,
                "model_url": f"/api/get_model/{model_id}"
            })
            
            print(f"通用请求处理成功，响应: {result}")
            return JSONResponse(content=result)
            
    except Exception as e:
        import traceback
        error_detail = f"An error occurred: {str(e)}\n{traceback.format_exc()}"
        print(error_detail)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"An error occurred: {str(e)}"}
        )
@app.get("/api/get_model/{model_id}")
async def get_model(model_id: str):
    """API端点：获取生成的3D模型文件"""
    model_path = OUTPUT_DIR / f"{model_id}.obj"
    print(f"请求模型文件: {model_path}")
    
    if not model_path.exists():
        # 检查是否有其他扩展名的文件
        possible_extensions = ['.obj', '.glb', '.gltf', '.stl']
        for ext in possible_extensions:
            alt_path = OUTPUT_DIR / f"{model_id}{ext}"
            if alt_path.exists():
                model_path = alt_path
                break
        else:
            print(f"模型文件未找到: {model_id}")
            raise HTTPException(status_code=404, detail="Model not found")
    
    print(f"返回模型文件: {model_path}")
    return FileResponse(model_path)

@app.get("/api/get_metadata/{model_id}")
async def get_metadata(model_id: str):
    """API端点：获取生成的3D模型的元数据"""
    metadata_path = OUTPUT_DIR / f"{model_id}.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Metadata not found")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return JSONResponse(content=metadata)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# 在main.py中添加以下端点
@app.get("/api/get_metadata/{model_id}")
async def get_metadata(model_id: str):
    """API端点：获取生成的3D模型的元数据"""
    metadata_path = OUTPUT_DIR / f"{model_id}.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Metadata not found")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return JSONResponse(content=metadata)
@app.get("/api/get_metadata/{model_id}")
async def get_metadata(model_id: str):
    """API端点：获取生成的3D模型的元数据"""
    metadata_path = OUTPUT_DIR / f"{model_id}.json"
    
    # 检查元数据文件是否存在
    if not metadata_path.exists():
        # 尝试查找是否有对应的模型文件
        model_path = OUTPUT_DIR / f"{model_id}.obj"
        if model_path.exists():
            # 如果模型文件存在但元数据不存在，创建一个基本的元数据
            basic_metadata = {
                "atoms": [],
                "bonds": [],
                "formula": "Unknown",
                "molecular_weight": 0,
                "smiles": "Unknown",
                "message": "元数据文件未找到，但模型文件存在"
            }
            return JSONResponse(content=basic_metadata)
        else:
            raise HTTPException(status_code=404, detail="Metadata not found")
    
    # 读取并返回元数据
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        return JSONResponse(content=metadata)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading metadata: {str(e)}")    