# TODO

- 可视化找问题
- 调整metric
- 筛选reads
- 实在不行才微调
- 增加训练数据来包含更多的特例
- 增加扩散模型的抽样来让模型收敛
- 提高学习率来加速扩散模型收敛
- metric包含野生型来击败无法预测野生型的模型
- 实在不行使用更大的数据集

- 直接基于python字典的参数管理（加入cheatsheet）
  - 把设置写在config.py模块
  - 每个设置是一个函数
  - 设置函数范围字典
  - 函数可以相互引用
    - 嵌套的子模块
    - 定义预设设置覆盖字典默认值
  - 设置函数可以接受kargws
    - kwargs字典key用.分割
    - 遍历kwargs的key，并嵌套的覆盖设置
    - 如果字典中没有定义该字段，就报错
  - 同样在config.py中定义命令行parser
    - 接受args函数
    - 默认sys.args[1:]
    - 所有arg都形如a.b.c=d
    - 需要转换d的类型
      - 是否有python内建的优雅的从字符串到类型的转换方法？
  - 用import导入config.py来使用设置
  - 基于上述系统的函数如果暴露给用户，输入应该始终为字典（cfg或者其数个子模块）
    - 保存结果时，为了可重复性，应当同事保存cfg
  - 在config.py中定义日志类
    - 初始化
      - 接收路径和flag（w或a）
      - flag为w和a
      - 只要文件存在，就打印警告
    - 调用
      - 接收任意字符串
      - with open(file, flag) as fd:
            fd.write(content)
            fd.flush()
