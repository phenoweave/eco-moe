#!/bin/zsh
# set_env.sh

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

case ":$PYTHONPATH:" in
  *":$SCRIPT_DIR:"*) ;;
  *) export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH" ;;
esac

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  if [[ -t 0 && -t 1 ]]; then
    read -r "configure_wandb?WANDB_API_KEY is not set. Enter it now? [y/N] "

    case "${configure_wandb:l}" in
      y|yes)
        read -rs "WANDB_API_KEY?Enter your W&B API key (input hidden): "
        echo
        ;;
    esac
  fi

  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export WANDB_API_KEY
    echo "W&B online logging enabled."
  else
    unset WANDB_API_KEY
    echo "WANDB_API_KEY was not provided; experiments will run in W&B offline mode."
  fi
else
  export WANDB_API_KEY
  echo "Using the WANDB_API_KEY already present in the environment."
fi

echo "Environment set up for eco-moe at $SCRIPT_DIR"
