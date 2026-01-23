"""Documentation Versioning and PDF Export Service"""

import json
import asyncio
from uuid import UUID
from datetime import datetime
from typing import Optional, Dict, Any
import markdown
from io import BytesIO

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_LEFT

from app.core.database import AsyncSessionLocal
from app.models.repo import DocSection, DocVersion
from app.models.project import Project


class VersionService:
    """Service for managing documentation versions and PDF exports."""
    
    @staticmethod
    async def get_latest_version(
        project_id: UUID,
        db: AsyncSession
    ) -> Optional[DocVersion]:
        """
        Get the most recent documentation version for a project.
        
        Args:
            project_id: The project ID
            db: AsyncSession for database operations
            
        Returns:
            The latest DocVersion or None
        """
        result = await db.execute(
            select(DocVersion)
            .where(DocVersion.project_id == project_id)
            .order_by(DocVersion.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def get_version_by_number(
        project_id: UUID,
        version_num: int,
        db: AsyncSession
    ) -> Optional[DocVersion]:
        """
        Get a specific documentation version by number.
        
        Args:
            project_id: The project ID
            version_num: The version number
            db: AsyncSession for database operations
            
        Returns:
            The DocVersion or None
        """
        result = await db.execute(
            select(DocVersion)
            .where(
                (DocVersion.project_id == project_id) &
                (DocVersion.version_num == version_num)
            )
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def create_version_snapshot(
        project_id: UUID,
        commit_sha: str,
        db: AsyncSession
    ) -> Optional[DocVersion]:
        """
        Create a snapshot of the current documentation state as a new version.
        
        Args:
            project_id: The project ID
            commit_sha: The commit SHA this version corresponds to
            db: AsyncSession for database operations
            
        Returns:
            The created DocVersion or None on error
        """
        try:
            print(f"Creating version snapshot for project {project_id}")
            
            # Get all current doc sections
            result = await db.execute(
                select(DocSection)
                .where(DocSection.project_id == project_id)
            )
            sections = result.scalars().all()
            
            if not sections:
                print(f"No sections found for project {project_id}")
                return None
            
            # Get next version number
            result = await db.execute(
                select(func.max(DocVersion.version_num))
                .where(DocVersion.project_id == project_id)
            )
            max_version = result.scalar() or 0
            next_version = max_version + 1
            
            # Compile content
            content_json = {
                "sections": {
                    section.section_name: {
                        "content": section.content or "",
                        "last_generated": section.last_generated.isoformat() if section.last_generated else None
                    }
                    for section in sections
                },
                "metadata": {
                    "total_sections": len(sections),
                    "generated_at": datetime.utcnow().isoformat()
                }
            }
            
            # Create Markdown document
            markdown_content = VersionService._compile_markdown(content_json)
            
            # Create PDF
            pdf_bytes = await asyncio.to_thread(
                VersionService._compile_pdf,
                markdown_content
            )
            
            # Create DocVersion entry
            doc_version = DocVersion(
                project_id=project_id,
                commit_sha=commit_sha,
                version_num=next_version,
                content_json=content_json,
                markdown_url=f"/api/v1/docs/{project_id}/versions/{next_version}/markdown",
                pdf_url=f"/api/v1/docs/{project_id}/versions/{next_version}/pdf"
            )
            
            db.add(doc_version)
            await db.commit()
            await db.refresh(doc_version)
            
            print(f"Version {next_version} created successfully")
            return doc_version
            
        except Exception as e:
            print(f"Error creating version snapshot: {e}")
            await db.rollback()
            return None
    
    @staticmethod
    def _compile_markdown(content_json: Dict[str, Any]) -> str:
        """
        Compile sections into a single Markdown document.
        
        Args:
            content_json: Dictionary with sections
            
        Returns:
            Markdown string
        """
        md_content = "# Project Documentation\n\n"
        md_content += f"*Generated: {content_json['metadata']['generated_at']}*\n\n"
        md_content += "## Table of Contents\n\n"
        
        # Generate TOC
        for section_name in content_json["sections"].keys():
            md_content += f"- [{section_name}](#{section_name.lower().replace(' ', '-')})\n"
        
        md_content += "\n---\n\n"
        
        # Add sections
        for section_name, section_data in content_json["sections"].items():
            md_content += f"## {section_name}\n\n"
            md_content += section_data["content"] + "\n\n"
            md_content += "---\n\n"
        
        return md_content
    
    @staticmethod
    def _compile_pdf(markdown_content: str) -> bytes:
        """
        Compile Markdown to PDF using ReportLab.
        
        Args:
            markdown_content: Markdown string
            
        Returns:
            PDF bytes
        """
        try:
            # Convert Markdown to HTML
            html_content = markdown.markdown(markdown_content)
            
            # Create in-memory PDF
            pdf_buffer = BytesIO()
            doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
            
            # Set up styles
            styles = getSampleStyleSheet()
            custom_style = ParagraphStyle(
                'CustomBody',
                parent=styles['BodyText'],
                fontSize=11,
                leading=14,
                fontName='Helvetica',
            )
            
            # Parse HTML and build document elements
            story = []
            
            # Simple HTML to Paragraph conversion
            # Split by common HTML tags and create paragraphs
            html_lines = html_content.split('\n')
            for line in html_lines:
                line = line.strip()
                if line:
                    # Clean up HTML tags for display
                    clean_text = line
                    for tag in ['<p>', '</p>', '<br>', '<br/>', '<h1>', '</h1>', 
                               '<h2>', '</h2>', '<h3>', '</h3>', '<strong>', '</strong>',
                               '<em>', '</em>', '<code>', '</code>']:
                        clean_text = clean_text.replace(tag, '')
                    
                    if clean_text:
                        story.append(Paragraph(clean_text, custom_style))
                        story.append(Spacer(1, 0.1*inch))
            
            # Build PDF
            doc.build(story)
            pdf_buffer.seek(0)
            return pdf_buffer.read()
        
        except Exception as e:
            print(f"Error compiling PDF: {e}")
            return b""
    
    @staticmethod
    async def get_version_diff(
        version1: DocVersion,
        version2: DocVersion
    ) -> str:
        """
        Generate a text diff between two documentation versions.
        
        Args:
            version1: First DocVersion
            version2: Second DocVersion
            
        Returns:
            Diff string
        """
        import difflib
        
        if not version1.content_json or not version2.content_json:
            return "Unable to generate diff: missing content"
        
        content1 = version1.content_json
        content2 = version2.content_json
        
        diff_lines = []
        diff_lines.append(f"Diff between Version {version1.version_num} and Version {version2.version_num}\n")
        diff_lines.append("=" * 60 + "\n")
        
        # Compare each section
        all_sections = set(content1.get("sections", {}).keys()) | set(content2.get("sections", {}).keys())
        
        for section_name in sorted(all_sections):
            section1 = content1.get("sections", {}).get(section_name, {})
            section2 = content2.get("sections", {}).get(section_name, {})
            
            text1 = section1.get("content", "").split("\n")
            text2 = section2.get("content", "").split("\n")
            
            if text1 != text2:
                diff_lines.append(f"\n## Section: {section_name}\n")
                
                diff = difflib.unified_diff(
                    text1,
                    text2,
                    lineterm="",
                    fromfile=f"v{version1.version_num}",
                    tofile=f"v{version2.version_num}"
                )
                
                diff_lines.extend(list(diff))
        
        return "\n".join(diff_lines)
