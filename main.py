import os
from crewai import Agent, Task, Crew, Process
from langchain.tools import tool
from dotenv import load_dotenv


# ==========================================
# 第一部分：定义你的“遥感工具箱” (Tools)
# 这些是 Agent 真正干活时调用的函数
# ==========================================

@tool("获取卫星影像工具")
def fetch_imagery(location: str, date: str) -> str:
    """根据位置和日期检索并下载卫星影像。参数: location (str), date (str)"""
    # 真实场景：这里写 GEE 或 STAC 的下载代码
    return f"成功：已获取 {location} 在 {date} 的 Sentinel-2 影像，路径为 /data/raw/{location}_{date}.tif"


@tool("运行深度学习解译工具")
def run_cv_model(image_path: str, disaster_type: str) -> str:
    """运行深度学习模型提取灾害掩膜。参数: image_path (str), disaster_type (str)"""
    # 真实场景：这里写 PyTorch 加载你训练的 UNet 模型进行推理的代码
    return f"成功：已完成 {disaster_type} 的图像分割，结果保存为 /data/processed/damage_mask.geojson"


@tool("执行空间叠加分析工具")
def spatial_analysis(geojson_path: str, location: str) -> str:
    """执行 GIS 空间分析计算损失。参数: geojson_path (str), location (str)"""
    # 真实场景：这里用 Geopandas 读取掩膜并叠加 OSM 道路/建筑数据
    return f"分析报告：{location} 灾害导致约 15.4 平方公里受灾，影响建筑 210 栋，主要道路中断 2 条。"


# ==========================================
# 第二部分：定义你的“员工” (Agents)
# ==========================================

def create_agents():
    data_engineer = Agent(
        role='遥感数据工程师',
        goal='第一时间获取灾区的高质量、无云卫星影像数据',
        backstory='你精通 GEE 和各类卫星数据接口，擅长数据检索与预处理。',
        tools=[fetch_imagery],
        verbose=True
    )

    cv_expert = Agent(
        role='计算机视觉解译专家',
        goal='使用先进的深度学习模型，从影像中精准提取受灾范围边界',
        backstory='你深耕遥感图像分割，擅长通过变化检测技术识别滑坡、水灾等灾害特征。',
        tools=[run_cv_model],
        verbose=True
    )

    gis_expert = Agent(
        role='GIS 灾情评估专家',
        goal='结合基础地理数据，量化受灾损失并生成结构化报告',
        backstory='你擅长空间叠置分析，能将冰冷的掩膜数据转化为具有决策价值的受灾统计数据。',
        tools=[spatial_analysis],
        verbose=True
    )
    return data_engineer, cv_expert, gis_expert


# ==========================================
# 第三部分：定义“工作流”并执行
# ==========================================

def run_system():
    # 1. 尝试加载环境变量（如果有的话）
    load_dotenv()

    # 2. 检查必须的 API Key
    # CrewAI 默认需要 OpenAI 的 Key 作为大脑
    if not os.getenv("OPENAI_API_KEY"):
        print("\n[警告] 未检测到 OPENAI_API_KEY 环境变量！")
        print("为了让 Agent 思考，你需要在运行前设置环境变量，或者取消下面这行的注释并填入你的 Key：")
        # os.environ["OPENAI_API_KEY"] = "sk-xxxxxxxxxxxxxxxxxxxxxxxx"
        return

    # 3. 创建 Agents
    data_eng, cv_exp, gis_exp = create_agents()

    # 4. 配置本次任务的参数
    target_location = "四川甘孜山区"
    target_date = "2026-05-01"
    disaster = "山体滑坡"

    # 5. 分配 Tasks
    task1 = Task(
        description=f'使用工具检索并准备好 {target_location} 在 {target_date} 的影像数据。',
        expected_output='影像数据的本地存储路径清单。',
        agent=data_eng
    )

    task2 = Task(
        description=f'基于获取的影像，调用解译工具提取 {disaster} 的受灾范围。',
        expected_output='受灾范围 GeoJSON 文件的完整路径。',
        agent=cv_exp
    )

    task3 = Task(
        description=f'拿到解译结果后，对 {target_location} 进行空间分析，统计受损的建筑物和道路。',
        expected_output='一份包含定量数据的结构化灾害评估总结报告。',
        agent=gis_exp
    )

    # 6. 组建团队并开工
    crew = Crew(
        agents=[data_eng, cv_exp, gis_exp],
        tasks=[task1, task2, task3],
        process=Process.sequential,  # 顺序执行
        verbose=True
    )

    print(f"正在执行 {target_location} {disaster} 自动化监测...\n")
    result = crew.kickoff()

    # 7. 打印最终结果
    print("\n" + "=" * 40)
    print("📋 最终综合灾情监测报告")
    print("=" * 40)
    print(result)


if __name__ == "__main__":
    run_system()