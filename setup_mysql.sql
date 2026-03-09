-- MySQL Database Setup for Code Evaluation System
-- Run this script to manually create database and user

-- Create database
CREATE DATABASE IF NOT EXISTS code_evaluation
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

-- Use the database
USE code_evaluation;

-- Create dedicated user (recommended for production)
-- Replace 'your_secure_password' with a strong password
CREATE USER IF NOT EXISTS 'codeeval_user'@'localhost' 
IDENTIFIED BY 'your_secure_password';

-- Grant privileges
GRANT ALL PRIVILEGES ON code_evaluation.* TO 'codeeval_user'@'localhost';
FLUSH PRIVILEGES;

-- Verify database created
SHOW DATABASES LIKE 'code_evaluation';

-- Show current user privileges
SHOW GRANTS FOR 'codeeval_user'@'localhost';

-- Note: After running this script, update your .env file:
-- DATABASE_URL=mysql+pymysql://codeeval_user:your_secure_password@localhost:3306/code_evaluation
