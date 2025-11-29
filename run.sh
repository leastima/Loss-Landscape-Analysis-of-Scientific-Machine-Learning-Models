#!/bin/bash
# run.sh: Run .sh script with nohup, ensure executable, and send Slack notification when done.
# What a genius idea!

# Path to webhook URL file (in home directory)
WEBHOOK_FILE=/jumbo/yaoqingyang/kenzhong/slack_webhook.txt

# Path to the script to run (relative to current directory)
SCRIPT=./parallel_sweep.sh
SCRIPT_DESCRIPTION="Parallel sweep test of migrated multiadam."

# Check if webhook file exists
if [ ! -f "$WEBHOOK_FILE" ]; then
    echo "Error: Webhook file $WEBHOOK_FILE not found!"
    exit 1
fi

# Check if script exists
if [ ! -f "$SCRIPT" ]; then
    echo "Error: Script $SCRIPT not found!"
    exit 1
fi

# Make the script executable
chmod +x "$SCRIPT"

# Load webhook URL into variable for security
WEBHOOK_URL=$(cat "$WEBHOOK_FILE")

# Run the job and send notification
nohup bash -c "$SCRIPT > out.log 2>&1 && curl -s -X POST -H 'Content-type: application/json' --data '{\"text\":\"$SCRIPT_DESCRIPTION - Job finished!\"}' \"$WEBHOOK_URL\" || curl -s -X POST -H 'Content-type: application/json' --data '{\"text\":\"Job failed!\"}' \"$WEBHOOK_URL\"" &

# Print PID for reference
echo "Job started with PID $!"