# model_3d_generator.py
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors
from rdkit.Chem import rdMolDescriptors
import trimesh
import json
from pathlib import Path
import re

# 扩展化学名称到SMILES的映射
CHEMICAL_DICTIONARY = {
    # 水和水相关
    "water": "O", "h2o": "O", "dihydrogen monoxide": "O",
    
    # 常见有机物
    "methane": "C", "ethane": "CC", "propane": "CCC", "butane": "CCCC",
    "pentane": "CCCCC", "hexane": "CCCCCC", "heptane": "CCCCCCC", "octane": "CCCCCCCC",
    "ethene": "C=C", "ethylene": "C=C", "ethyne": "C#C", "acetylene": "C#C",
    "benzene": "c1ccccc1", "toluene": "Cc1ccccc1", "xylene": "Cc1ccccc1C",
    
    # 醇类
    "methanol": "CO", "ethanol": "CCO", "propanol": "CCCO", "isopropanol": "CC(O)C",
    
    # 酸类
    "formic acid": "C(=O)O", "acetic acid": "CC(=O)O", "benzoic acid": "c1ccccc1C(=O)O",
    
    # 糖类
    "glucose": "C(C1C(C(C(C(O1)O)O)O)O)O", "fructose": "C(C1C(C(C(O1)(CO)O)O)O)O",
    "sucrose": "C(C1C(C(C(C(O1)OC2(C(C(C(O2)CO)O)O)CO)O)O)O)O",
    
    # 生物分子
    "alanine": "CC(C(=O)O)N", "glycine": "C(C(=O)O)N", "valine": "CC(C)C(C(=O)O)N",
    "leucine": "CC(C)CC(C(=O)O)N", "serine": "C(C(C(=O)O)N)O",
    "adenine": "c1nc(c2c(n1)ncn2)N", "thymine": "CC1CNC(=O)NC1=O",
    "cytosine": "c1cnc(=O)[nH]c1N", "guanine": "c1nc2c(n1C)NC(=O)NC2=O",
    "uracil": "O=C1NC=CNC1=O",
    
    # 常见药物
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O", "ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1", "caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    
    # 无机物（用特殊标记表示）
    "sodium chloride": "[Na+].[Cl-]", "table salt": "[Na+].[Cl-]",
    "hydrochloric acid": "Cl", "sulfuric acid": "OS(=O)(=O)O",
}

# 原子颜色映射（基于CPK着色方案）
ATOM_COLORS = {
    'H': (1.0, 1.0, 1.0),    # 白色
    'C': (0.5, 0.5, 0.5),    # 灰色
    'N': (0.0, 0.0, 1.0),    # 蓝色
    'O': (1.0, 0.0, 0.0),    # 红色
    'F': (0.0, 1.0, 0.0),    # 绿色
    'Cl': (0.0, 1.0, 0.0),   # 绿色
    'Br': (0.6, 0.2, 0.0),   # 深红色
    'I': (0.4, 0.0, 0.7),    # 紫色
    'S': (1.0, 1.0, 0.0),    # 黄色
    'P': (1.0, 0.5, 0.0),    # 橙色
    'Li': (0.5, 0.0, 0.0),   # 深红色
    'Na': (0.5, 0.0, 0.0),   # 深红色
    'K': (0.5, 0.0, 0.0),    # 深红色
    'Mg': (0.0, 0.5, 0.0),   # 深绿色
    'Ca': (0.0, 0.5, 0.0),   # 深绿色
    'Fe': (1.0, 0.5, 0.0),   # 橙色
    'Cu': (1.0, 0.5, 0.0),   # 橙色
}

# 原子半径映射（基于范德华半径，缩放为适合可视化的尺寸）
ATOM_RADII = {
    'H': 0.25, 'C': 0.70, 'N': 0.65, 'O': 0.60, 'F': 0.50,
    'Cl': 1.00, 'Br': 1.15, 'I': 1.40, 'S': 1.00, 'P': 1.00,
    'Li': 0.90, 'Na': 1.20, 'K': 1.50, 'Mg': 1.00, 'Ca': 1.20,
    'Fe': 1.00, 'Cu': 1.00,
}

def get_atom_radius(atom_symbol):
    """获取原子的显示半径"""
    return ATOM_RADII.get(atom_symbol, 0.7)  # 默认值

def get_atom_color(atom_symbol):
    """获取原子的显示颜色"""
    return ATOM_COLORS.get(atom_symbol, (0.5, 0.5, 0.5))  # 默认灰色

def parse_chemical_input(input_text):
    """解析化学输入，识别化学式、名称或SMILES表示法"""
    input_text = input_text.strip()
    
    # 检查是否是简单的化学式（如H2O, CH4）
    if re.match(r'^[A-Za-z0-9+\-\.\(\)\[\]]+$', input_text):
        # 尝试直接作为SMILES处理
        mol = Chem.MolFromSmiles(input_text)
        if mol is not None:
            return input_text, "SMILES"
    
    # 检查是否是IUPAC名称或常见名称
    lower_input = input_text.lower()
    if lower_input in CHEMICAL_DICTIONARY:
        return CHEMICAL_DICTIONARY[lower_input], "SMILES"
    
    # 尝试处理简单的化学式（如H2O）
    try:
        # 这是一个简化的化学式解析，实际应用中可能需要更复杂的处理
        # 这里我们只是尝试添加括号使其成为有效的SMILES
        formatted = re.sub(r'([A-Z][a-z]?)(\d+)', r'\1\2', input_text)
        mol = Chem.MolFromSmiles(formatted)
        if mol is not None:
            return formatted, "SMILES"
    except:
        pass
    
    return None, "无法识别的化学输入"

def generate_chemical_structure(chemical_input):
    """使用RDKit生成化学结构的3D模型"""
    print(f"生成化学结构: {chemical_input}")
    
    try:
        # 解析输入
        smiles, input_type = parse_chemical_input(chemical_input)
        if smiles is None:
            return None, f"无法解析化学输入: {chemical_input}"
        
        # 从SMILES创建分子
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, "无法从SMILES创建分子"
        
        # 添加氢原子并生成3D坐标
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=0xf00d)  # 固定随机种子以获得一致的结果
        AllChem.MMFFOptimizeMolecule(mol)
        
        # 获取原子坐标
        conf = mol.GetConformer()
        positions = conf.GetPositions()
        
        # 获取原子类型和键信息
        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
        bonds = []
        
        for bond in mol.GetBonds():
            bonds.append({
                'start': bond.GetBeginAtomIdx(),
                'end': bond.GetEndAtomIdx(),
                'type': str(bond.GetBondType()),
                'order': bond.GetBondTypeAsDouble()
            })
        
        # 计算分子描述符
        mol_weight = Descriptors.MolWt(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        
        # 创建结果字典
        result = {
            'atoms': atoms,
            'positions': positions.tolist(),
            'bonds': bonds,
            'smiles': smiles,
            'molecular_weight': mol_weight,
            'formula': formula,
            'input_type': input_type
        }
        
        return result, None
        
    except Exception as e:
        return None, f"生成化学结构时出错: {str(e)}"

def create_3d_model_file(chemical_data, output_path):
    """从化学数据创建3D模型文件"""
    try:
        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        vertices = np.array(chemical_data['positions'])
        
        # 创建原子球体
        atom_meshes = []
        atom_info = []  # 存储原子信息，用于前端显示
        
        for i, (atom, pos) in enumerate(zip(chemical_data['atoms'], vertices)):
            # 获取原子半径和颜色
            radius = get_atom_radius(atom)
            color = get_atom_color(atom)
            
            # 创建球体
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
            
            # 应用颜色（通过顶点颜色实现）
            sphere.visual.vertex_colors = [int(c * 255) for c in color] * len(sphere.vertices)
            
            sphere.apply_translation(pos)
            atom_meshes.append(sphere)
            
            # 存储原子信息
            atom_info.append({
                'index': i,
                'element': atom,
                'position': pos.tolist(),
                'color': color,
                'radius': radius
            })
        
        # 创建键圆柱体
        bond_meshes = []
        bond_info = []  # 存储键信息，用于前端显示
        
        for bond in chemical_data['bonds']:
            start_idx, end_idx = bond['start'], bond['end']
            start_pos, end_pos = vertices[start_idx], vertices[end_idx]
            
            # 计算键的中点、方向和长度
            center = (start_pos + end_pos) / 2
            direction = end_pos - start_pos
            length = np.linalg.norm(direction)
            direction = direction / length
            
            # 确定键半径（基于键级）
            bond_radius = 0.1 * min(1.5, max(0.5, bond.get('order', 1.0)))
            
            # 创建圆柱体
            cylinder = trimesh.creation.cylinder(radius=bond_radius, height=length)
            
            # 设置键颜色（灰色）
            cylinder.visual.vertex_colors = [128, 128, 128] * len(cylinder.vertices)
            
            # 旋转圆柱体以对齐方向
            axis = np.cross([0, 0, 1], direction)
            angle = np.arccos(np.dot([0, 0, 1], direction))
            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
                rotation_matrix = trimesh.transformations.rotation_matrix(angle, axis)
                cylinder.apply_transform(rotation_matrix)
            
            cylinder.apply_translation(center)
            
            bond_meshes.append(cylinder)
            
            # 存储键信息
            bond_info.append({
                'start': start_idx,
                'end': end_idx,
                'type': bond['type'],
                'order': bond.get('order', 1.0),
                'center': center.tolist(),
                'length': length
            })
        
        # 合并所有网格
        if atom_meshes and bond_meshes:
            full_mesh = trimesh.util.concatenate(atom_meshes + bond_meshes)
        elif atom_meshes:
            full_mesh = trimesh.util.concatenate(atom_meshes)
        else:
            full_mesh = trimesh.Trimesh()
        
        # 导出为OBJ文件
        full_mesh.export(output_path)
        print(f"模型文件已保存: {output_path}")
        
        # 创建元数据文件
        metadata = {
            'atoms': atom_info,
            'bonds': bond_info,
            'formula': chemical_data.get('formula', ''),
            'molecular_weight': chemical_data.get('molecular_weight', 0),
            'smiles': chemical_data.get('smiles', ''),
            'input_type': chemical_data.get('input_type', '')
        }
        
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"元数据文件已保存: {metadata_path}")
        return True, None
        
    except Exception as e:
        import traceback
        print(f"创建3D模型文件时出错: {str(e)}")
        print(traceback.format_exc())
        return False, f"创建3D模型文件时出错: {str(e)}"

def process_general_3d_request(input_text):
    """处理通用3D生成请求"""
    print(f"处理通用3D请求: {input_text}")
    
    # 这里可以添加更多通用3D对象的生成逻辑
    # 目前返回一个简单响应
    return {
        "status": "success",
        "message": f"已收到通用3D请求: {input_text}",
        "model_type": "general"
    }
