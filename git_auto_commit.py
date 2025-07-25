#!/usr/bin/env python3
"""
SASGEN Git Auto-Commit Tool
自动提交和推送修改到GitHub的工具
"""

import subprocess
import sys
import datetime
from pathlib import Path

def run_command(cmd, check=True):
    """运行命令并返回结果"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=check)
        return result.stdout.strip(), result.stderr.strip()
    except subprocess.CalledProcessError as e:
        if check:
            print(f"命令执行失败: {cmd}")
            print(f"错误: {e.stderr}")
            return None, e.stderr
        return e.stdout, e.stderr

def check_git_status():
    """检查git状态"""
    stdout, stderr = run_command("git status --porcelain")
    if stdout:
        return True, stdout
    return False, ""

def auto_commit_and_push(message=None):
    """自动提交并推送修改"""
    print("🔍 检查Git状态...")
    
    has_changes, status = check_git_status()
    if not has_changes:
        print("✅ 没有需要提交的修改")
        return True
    
    print("📝 发现以下修改:")
    print(status)
    
    # 添加所有修改
    print("➕ 添加修改到暂存区...")
    stdout, stderr = run_command("git add .")
    if stderr:
        print(f"❌ 添加文件失败: {stderr}")
        return False
    
    # 生成提交消息
    if not message:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = f"Auto-commit: SASGEN updates {timestamp}"
    
    # 提交修改
    print(f"💾 提交修改: {message}")
    stdout, stderr = run_command(f'git commit -m "{message}"')
    if stderr and "nothing to commit" not in stderr:
        print(f"❌ 提交失败: {stderr}")
        return False
    
    # 推送到GitHub
    print("🚀 推送到GitHub...")
    stdout, stderr = run_command("git push origin master")
    if stderr and "Everything up-to-date" not in stderr:
        print(f"❌ 推送失败: {stderr}")
        return False
    
    print("✅ 成功提交并推送到GitHub!")
    return True

def main():
    """主函数"""
    print("🔧 SASGEN Git Auto-Commit Tool")
    print("=" * 40)
    
    # 检查是否在git仓库中
    if not Path(".git").exists():
        print("❌ 当前目录不是Git仓库")
        sys.exit(1)
    
    # 获取自定义提交消息
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
    else:
        message = None
    
    # 执行自动提交和推送
    success = auto_commit_and_push(message)
    
    if success:
        print("\n🎉 GitHub同步完成!")
        print("📋 查看仓库: https://github.com/szl666/SASGEN")
    else:
        print("\n❌ 同步失败，请检查错误信息")
        sys.exit(1)

if __name__ == "__main__":
    main() 