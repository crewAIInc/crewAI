from contextlib import suppress
import os

from crewai.tools.base_tool import BaseTool, _never_cache_function
from crewai.types.callback import SerializableCallable
from pydantic import BaseModel, Field


class S3ReaderToolInput(BaseModel):
    """Input schema for S3ReaderTool."""

    file_path: str = Field(
        ..., description="S3 file path (e.g., 's3://bucket-name/file-name')"
    )


class S3ReaderTool(BaseTool):
    name: str = "S3 Reader Tool"
    description: str = "Reads a file from Amazon S3 given an S3 file path"
    args_schema: type[BaseModel] = S3ReaderToolInput
    # Never cached: the file may have changed since the last identical call.
    cache_function: SerializableCallable = Field(default=_never_cache_function)
    package_dependencies: list[str] = Field(default_factory=lambda: ["boto3"])

    def _run(self, file_path: str) -> str:
        try:
            import boto3
            from botocore.exceptions import ClientError
        except ImportError as e:
            raise ImportError(
                "`boto3` package not found, please run `uv add boto3`"
            ) from e

        try:
            bucket_name, object_key = self._parse_s3_path(file_path)

            s3 = boto3.client(
                "s3",
                region_name=os.getenv("CREW_AWS_REGION", "us-east-1"),
                aws_access_key_id=os.getenv("CREW_AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("CREW_AWS_SEC_ACCESS_KEY"),
            )

            response = s3.get_object(Bucket=bucket_name, Key=object_key)
            body = response["Body"]
            try:
                result: str = body.read().decode("utf-8")
                return result
            finally:
                with suppress(Exception):
                    body.close()

        except ClientError as e:
            return f"Error reading file from S3: {e!s}"

    def _parse_s3_path(self, file_path: str) -> tuple[str, str]:
        parts = file_path.replace("s3://", "").split("/", 1)
        return parts[0], parts[1]
