"""
Data Collection Script for Financial LLM
Orchestrates the collection and processing of training data
"""

import sys
from pathlib import Path
import logging
import time
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_processing.redpajama_processor import RedPajamaProcessor
from data_processing.pdf_converter import PDFConverter
from data_processing.web_scraper import WebScraper

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Main data collection pipeline"""
    parser = argparse.ArgumentParser(description="Financial LLM Data Collection")
    parser.add_argument("--pdf_dir", type=str, default="data/pdfs", help="Directory containing PDFs (recursive)")
    parser.add_argument("--urls_file", type=str, default="urls.txt", help="Path to RedPajama URLs list")
    parser.add_argument("--download_count", type=int, default=5, help="Number of relevant URLs to download for a sample run")
    parser.add_argument("--max_workers", type=int, default=2, help="Max parallel downloads")
    parser.add_argument("--use_web_scraper", action="store_true", help="Use web scraper instead of RedPajama downloads")
    parser.add_argument("--articles_per_domain", type=int, default=25, help="Max articles to scrape per domain")
    args = parser.parse_args()

    print("Starting Financial LLM Data Collection")
    print("=" * 50)
    
    # Step 1: Process PDFs
    print("\nStep 1: Processing PDF documents...")
    pdf_converter = PDFConverter()
    
    # Check if PDFs exist (recursive)
    pdf_dir = Path(args.pdf_dir)
    pdf_files = list(pdf_dir.rglob("*.pdf")) if pdf_dir.exists() else []
    
    if pdf_files:
        print(f"Found {len(pdf_files)} PDF files to process under {pdf_dir}")
        converted = pdf_converter.convert_directory(args.pdf_dir)
        print(f"Successfully converted {len(converted)} PDFs to text")
    else:
        print(f"No PDF files found under {pdf_dir}")
        print("You can add financial reports, research papers, and educational PDFs there")
    
    # Step 2: Process Web Data
    if args.use_web_scraper:
        print("\nStep 2: Web scraping fresh content...")
        web_scraper = WebScraper()
        web_output = web_scraper.scrape_all_domains(max_per_domain=args.articles_per_domain)
        print(f"Web content saved to: {web_output}")
    else:
        print("\nStep 2: Processing RedPajama dataset...")
        redpajama_processor = RedPajamaProcessor()
        
        # Load URLs
        urls = redpajama_processor.load_urls(args.urls_file)
        if not urls:
            print("No URLs found. Please ensure urls.txt exists")
            return
        
        # Filter for relevant content
        print("Filtering URLs for relevant content...")
        relevant_urls = redpajama_processor.filter_relevant_urls(urls)
        print(f"Selected {len(relevant_urls)} relevant URLs from {len(urls)} total")
        
        # Download a small batch first (for testing)
        print("\nDownloading sample data (first N files for testing)...")
        sample_urls = relevant_urls[:args.download_count]  # Start small
        
        if sample_urls:
            downloaded = redpajama_processor.download_batch(sample_urls, max_workers=args.max_workers)
            print(f"Downloaded {len(downloaded)} files")
            
            # Process downloaded files
            if downloaded:
                print("Processing downloaded files...")
                output_file = redpajama_processor.process_all_files()
                print(f"Processed data saved to: {output_file}")
            else:
                print("No files were successfully downloaded")
    
    # Step 3: Create sample training data
    print("\nStep 3: Creating sample training data...")
    sample_data = create_sample_training_data()
    
    # Save sample data
    sample_file = Path("data/processed/sample_training_data.txt")
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(sample_file, 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(sample_data))
    
    print(f"Sample training data saved to: {sample_file}")
    
    # Summary
    print("\nData Collection Summary:")
    print("=" * 30)
    
    processed_dir = Path("data/processed")
    if processed_dir.exists():
        text_files = list(processed_dir.glob("*.txt"))
        total_size = sum(f.stat().st_size for f in text_files)
        print(f"Processed files: {len(text_files)}")
        print(f"Total data size: {total_size / 1024 / 1024:.2f} MB")
        
        for file in text_files:
            size_kb = file.stat().st_size / 1024
            print(f"   • {file.name}: {size_kb:.1f} KB")
    
    print("\nNext Steps:")
    print("1. Add more PDFs to data/pdfs/ for domain-specific training")
    print("2. Run training: python src/training/trainer.py")
    print("3. Test the model: python src/inference/chat_interface.py")
    
    print("\nYour Financial LLM is ready for training!")

def create_sample_training_data():
    """Create comprehensive sample training data"""
    return [
        # Financial content
        "Bitcoin reached a new all-time high of $65,000, driven by institutional adoption and growing mainstream acceptance. The cryptocurrency market capitalization exceeded $2 trillion, with Ethereum also showing strong performance at $4,000 per token.",
        
        "Portfolio diversification is a fundamental investment strategy that spreads risk across different asset classes, sectors, and geographic regions. A well-diversified portfolio typically includes stocks, bonds, real estate, and alternative investments.",
        
        "Technical analysis involves studying price charts and trading volumes to predict future market movements. Key indicators include moving averages, relative strength index (RSI), and Bollinger bands.",
        
        "The Federal Reserve's monetary policy decisions significantly impact financial markets. Interest rate changes affect bond prices, currency values, and equity valuations across all sectors.",
        
        # Cybersecurity content
        "Ethical hacking, also known as penetration testing, involves authorized attempts to gain unauthorized access to computer systems, applications, and data. The goal is to identify security vulnerabilities before malicious hackers can exploit them.",
        
        "SQL injection attacks occur when malicious code is inserted into application queries, allowing attackers to access, modify, or delete database information. Prevention involves using parameterized queries and input validation.",
        
        "Multi-factor authentication (MFA) significantly enhances security by requiring users to provide multiple forms of verification. This typically includes something you know (password), something you have (phone), and something you are (biometric).",
        
        "Network security monitoring involves continuous surveillance of network traffic to detect suspicious activities, unauthorized access attempts, and potential security breaches in real-time.",
        
        # Robotics content
        "Industrial robotics has revolutionized manufacturing through precise automation, increased efficiency, and improved safety. Modern robots use advanced sensors, machine learning algorithms, and computer vision for complex tasks.",
        
        "Autonomous vehicles rely on a combination of sensors including LiDAR, cameras, radar, and GPS to navigate safely. Machine learning algorithms process this sensor data to make real-time driving decisions.",
        
        "Robot kinematics involves the mathematical modeling of robot motion without considering the forces that cause the motion. Forward kinematics determines end-effector position from joint angles.",
        
        "Human-robot interaction (HRI) focuses on designing robots that can work safely and effectively alongside humans in shared workspaces, requiring advanced perception and decision-making capabilities.",
        
        # Mathematics content
        "Calculus is fundamental to understanding rates of change and accumulation. The derivative measures instantaneous rate of change, while the integral calculates the area under curves and total accumulation.",
        
        "Linear algebra provides the mathematical foundation for machine learning, computer graphics, and data analysis. Matrices and vectors are essential tools for representing and manipulating multidimensional data.",
        
        "Probability theory and statistics are crucial for risk assessment, data analysis, and decision-making under uncertainty. Bayes' theorem helps update probabilities based on new evidence.",
        
        "Optimization algorithms find the best solution among many possibilities. Gradient descent is widely used in machine learning to minimize cost functions and train neural networks.",
        
        # Interdisciplinary content
        "Quantitative finance combines mathematical models, statistical analysis, and computational methods to analyze financial markets and manage investment risk. Monte Carlo simulations help model complex financial scenarios.",
        
        "Algorithmic trading uses computer programs to execute trades based on predefined criteria, market conditions, and mathematical models. High-frequency trading can execute thousands of trades per second.",
        
        "Blockchain technology provides a decentralized, immutable ledger system that ensures transparency and security in financial transactions without requiring a central authority or intermediary.",
        
        "Machine learning applications in cybersecurity include anomaly detection, malware classification, and behavioral analysis to identify potential threats and security breaches automatically.",
        
        "Financial risk management involves identifying, analyzing, and mitigating potential losses in investment portfolios through diversification, hedging strategies, and quantitative risk models.",
        
        "Cryptographic protocols ensure secure communication and data protection through mathematical algorithms that encrypt sensitive information and verify digital identities and transactions."
    ]

if __name__ == "__main__":
    main()
